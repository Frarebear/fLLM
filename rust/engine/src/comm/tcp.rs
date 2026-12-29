//! Multi-node rendezvous and the socket transport.
//!
//! `TcpStore` is a tiny key-value server (rank 0's node runs it on `--master-addr:--master-port`): ranks publish small values (their
//! listening address, an `ncclUniqueId`) and read the values of the others, blocking until they exist. `SocketFabric` connects all
//! ranks in a full mesh of TCP connections and carries the control traffic and the host collectives between nodes.
use super::fabric::{default_timeout, Fabric, Inbox};
use super::CommResult;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const OP_SET: u8 = 1;
const OP_GET: u8 = 2;

/// Handshake tail after the rank: the group protocol number and a magic word.
/// Both sides answer: the connector writes its tail and then waits at most
/// `HELLO_WAIT` for the acceptor's, the acceptor writes its own after reading
/// the connector's. No answer (or a wrong number/magic) is refused with one
/// sentence, before anything is loaded.
///
/// What an older build (no tail at all, as on main before this change) does,
/// byte for byte: its `adopt()` reader reads a 12-byte head per frame
/// (channel u32 + length u64) and then that many payload bytes. Our 8 tail
/// bytes become the first 8 bytes of that head — channel = our protocol number,
/// and the length's low 4 bytes are our magic (0x464C_4C4D ≈ 1.18 GB) — so its
/// reader blocks in `read_exact_vec` waiting for ~1.18 GB that never arrive.
/// Nothing is closed and nothing is printed; the old rank simply never answers
/// a step, and the new side's hello wait (or, failing that, the start exchange)
/// is what surfaces the mismatch. There is no field in the old build to answer
/// with, so it cannot be told in words.
const HELLO_MAGIC: u32 = 0x464c_4c4d; // "FLLM"
const HELLO_WAIT: Duration = Duration::from_secs(5);

fn hello_tail() -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0..4].copy_from_slice(&crate::parallel::ctx::PROTOCOL.to_le_bytes());
    out[4..8].copy_from_slice(&HELLO_MAGIC.to_le_bytes());
    out
}

/// Read the handshake tail from an accepted socket: `Some(protocol)` for a peer
/// of this build generation, `None` for an older build (only the rank arrived).
fn read_hello_tail(stream: &mut TcpStream) -> Option<u32> {
    let _ = stream.set_read_timeout(Some(HELLO_WAIT));
    let mut tail = [0u8; 8];
    let got = stream.read_exact(&mut tail).is_ok();
    let _ = stream.set_read_timeout(None);
    if !got {
        return None;
    }
    let magic = u32::from_le_bytes(tail[4..8].try_into().unwrap());
    (magic == HELLO_MAGIC).then(|| u32::from_le_bytes(tail[0..4].try_into().unwrap()))
}

fn io_error(context: &str, error: std::io::Error) -> String {
    format!("{context}: {error}")
}

fn read_exact_vec(stream: &mut TcpStream, len: usize) -> std::io::Result<Vec<u8>> {
    // never trust a length field with an allocation: grow while reading
    let mut out = Vec::new();
    let mut limited = stream.take(len as u64);
    limited.read_to_end(&mut out)?;
    if out.len() != len {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(out)
}

#[derive(Default)]
struct StoreState {
    values: HashMap<String, Vec<u8>>,
}

struct StoreShared {
    state: Mutex<StoreState>,
    changed: Condvar,
    stop: AtomicBool,
}

/// The server half. Dropping it stops accepting connections.
pub struct TcpStore {
    addr: SocketAddr,
    shared: Arc<StoreShared>,
}

impl TcpStore {
    /// Listen on `bind` (`"0.0.0.0:29500"`, port 0 picks a free one).
    pub fn serve(bind: &str) -> CommResult<Self> {
        let listener = TcpListener::bind(bind).map_err(|e| io_error(&format!("cannot listen on {bind}"), e))?;
        let addr = listener.local_addr().map_err(|e| io_error("local address", e))?;
        let shared = Arc::new(StoreShared { state: Mutex::new(StoreState::default()), changed: Condvar::new(), stop: AtomicBool::new(false) });
        let accept_shared = shared.clone();
        std::thread::Builder::new()
            .name("fllm-store".into())
            .spawn(move || {
                for stream in listener.incoming() {
                    if accept_shared.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(stream) = stream else { continue };
                    let shared = accept_shared.clone();
                    let _ = std::thread::Builder::new().name("fllm-store-conn".into()).spawn(move || serve_connection(stream, shared));
                }
            })
            .map_err(|e| io_error("cannot start the store thread", e))?;
        Ok(Self { addr, shared })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

impl Drop for TcpStore {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        // wake the accept loop
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
    }
}

fn serve_connection(mut stream: TcpStream, shared: Arc<StoreShared>) {
    let _ = stream.set_nodelay(true);
    loop {
        let mut op = [0u8; 1];
        if stream.read_exact(&mut op).is_err() {
            return;
        }
        let mut len = [0u8; 4];
        if stream.read_exact(&mut len).is_err() {
            return;
        }
        let key_len = u32::from_le_bytes(len) as usize;
        if key_len > 4096 {
            return;
        }
        let Ok(key) = read_exact_vec(&mut stream, key_len) else { return };
        let key = String::from_utf8_lossy(&key).into_owned();
        match op[0] {
            OP_SET => {
                let mut len = [0u8; 8];
                if stream.read_exact(&mut len).is_err() {
                    return;
                }
                let value_len = u64::from_le_bytes(len) as usize;
                if value_len > 64 << 20 {
                    return;
                }
                let Ok(value) = read_exact_vec(&mut stream, value_len) else { return };
                shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner).values.insert(key, value);
                shared.changed.notify_all();
                if stream.write_all(&[0]).is_err() {
                    return;
                }
            }
            OP_GET => {
                let mut ms = [0u8; 8];
                if stream.read_exact(&mut ms).is_err() {
                    return;
                }
                let deadline = Instant::now() + Duration::from_millis(u64::from_le_bytes(ms));
                let mut state = shared.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let found = loop {
                    if let Some(value) = state.values.get(&key) {
                        break Some(value.clone());
                    }
                    let now = Instant::now();
                    if now >= deadline {
                        break None;
                    }
                    state = shared.changed.wait_timeout(state, deadline - now).unwrap_or_else(std::sync::PoisonError::into_inner).0;
                };
                drop(state);
                let reply = match found {
                    Some(value) => {
                        let mut reply = vec![0u8];
                        reply.extend_from_slice(&(value.len() as u64).to_le_bytes());
                        reply.extend_from_slice(&value);
                        reply
                    }
                    None => vec![1u8],
                };
                if stream.write_all(&reply).is_err() {
                    return;
                }
            }
            _ => return,
        }
    }
}

/// The client half: one connection, used by one thread at a time.
pub struct StoreClient {
    stream: Mutex<TcpStream>,
    timeout: Duration,
}

impl StoreClient {
    /// Connect to the store at `addr`, retrying until it is up (the other nodes start in any order).
    pub fn connect(addr: &str, timeout: Duration) -> CommResult<Self> {
        let deadline = Instant::now() + timeout;
        let mut last = String::new();
        loop {
            let resolved: Vec<SocketAddr> = addr.to_socket_addrs().map_err(|e| io_error(&format!("cannot resolve {addr}"), e))?.collect();
            for candidate in &resolved {
                match TcpStream::connect_timeout(candidate, Duration::from_secs(2)) {
                    Ok(stream) => {
                        let _ = stream.set_nodelay(true);
                        return Ok(Self { stream: Mutex::new(stream), timeout });
                    }
                    Err(e) => last = e.to_string(),
                }
            }
            if Instant::now() >= deadline {
                return Err(format!("cannot reach the rendezvous store at {addr} within {} s ({last})", timeout.as_secs()));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    /// The address of this machine on the interface that reaches the store (what the other nodes should connect to).
    pub fn local_ip(&self) -> String {
        let stream = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        stream.local_addr().map_or_else(|_| "127.0.0.1".to_owned(), |a| a.ip().to_string())
    }

    pub fn set(&self, key: &str, value: &[u8]) -> CommResult<()> {
        let mut stream = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut request = vec![OP_SET];
        request.extend_from_slice(&(key.len() as u32).to_le_bytes());
        request.extend_from_slice(key.as_bytes());
        request.extend_from_slice(&(value.len() as u64).to_le_bytes());
        request.extend_from_slice(value);
        stream.write_all(&request).map_err(|e| io_error("store set", e))?;
        let mut ack = [0u8; 1];
        stream.read_exact(&mut ack).map_err(|e| io_error("store set", e))?;
        Ok(())
    }

    /// Block until `key` exists (at most the client's timeout).
    pub fn get(&self, key: &str) -> CommResult<Vec<u8>> {
        let mut stream = self.stream.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut request = vec![OP_GET];
        request.extend_from_slice(&(key.len() as u32).to_le_bytes());
        request.extend_from_slice(key.as_bytes());
        request.extend_from_slice(&(self.timeout.as_millis() as u64).to_le_bytes());
        stream.write_all(&request).map_err(|e| io_error("store get", e))?;
        let mut status = [0u8; 1];
        stream.set_read_timeout(Some(self.timeout + Duration::from_secs(5))).map_err(|e| io_error("store get", e))?;
        stream.read_exact(&mut status).map_err(|e| io_error("store get", e))?;
        if status[0] != 0 {
            return Err(format!("timed out after {} s waiting for '{key}' in the rendezvous store (is every node started?)", self.timeout.as_secs()));
        }
        let mut len = [0u8; 8];
        stream.read_exact(&mut len).map_err(|e| io_error("store get", e))?;
        read_exact_vec(&mut stream, u64::from_le_bytes(len) as usize).map_err(|e| io_error("store get", e))
    }
}

/// Where the rendezvous happens (`--nnodes --node-rank --master-addr --master-port`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RendezvousConfig {
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: String,
    pub master_port: u16,
}

impl RendezvousConfig {
    pub fn single_node() -> Self {
        Self { nnodes: 1, node_rank: 0, master_addr: "127.0.0.1".into(), master_port: 29500 }
    }

    pub fn validate(&self) -> CommResult<()> {
        if self.nnodes == 0 || self.node_rank >= self.nnodes {
            return Err(format!("--node-rank {} is not valid for --nnodes {}", self.node_rank, self.nnodes));
        }
        if self.nnodes > 1 && self.master_addr.trim().is_empty() {
            return Err("--master-addr is required when --nnodes is larger than 1".into());
        }
        Ok(())
    }
}

/// Node 0 starts the store; every node (node 0 included) returns a client.
pub struct Rendezvous {
    _server: Option<TcpStore>,
    pub client: Arc<StoreClient>,
}

impl Rendezvous {
    pub fn start(config: &RendezvousConfig) -> CommResult<Self> {
        config.validate()?;
        let timeout = default_timeout();
        let server = if config.node_rank == 0 { Some(TcpStore::serve(&format!("0.0.0.0:{}", config.master_port))?) } else { None };
        let target = match &server {
            Some(server) => format!("127.0.0.1:{}", server.addr().port()),
            None => format!("{}:{}", config.master_addr, config.master_port),
        };
        let client = Arc::new(StoreClient::connect(&target, timeout)?);
        Ok(Self { _server: server, client })
    }
}

struct SocketShared {
    rank: usize,
    size: usize,
    inbox: Inbox,
    writers: Vec<Mutex<Option<TcpStream>>>,
    aborted: Arc<AtomicBool>,
}

/// Full mesh of TCP connections between all ranks of the world. Frame: `chan: u32, len: u64, bytes`.
pub struct SocketFabric {
    shared: Arc<SocketShared>,
}

impl SocketFabric {
    /// Join the mesh as `rank` of `size`. `host` is the address the other ranks reach this rank on. The ranks find each other
    /// through `store` (`fabric/<group>/addr/<rank>`); `group` separates several meshes that share one store.
    pub fn connect(store: &StoreClient, group: &str, rank: usize, size: usize, host: &str) -> CommResult<Arc<dyn Fabric>> {
        let timeout = default_timeout();
        let listener = TcpListener::bind("0.0.0.0:0").map_err(|e| io_error("cannot open a listening socket", e))?;
        let port = listener.local_addr().map_err(|e| io_error("local address", e))?.port();
        store.set(&format!("fabric/{group}/addr/{rank}"), format!("{host}:{port}").as_bytes())?;
        let aborted = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(SocketShared {
            rank,
            size,
            inbox: Inbox::new(aborted.clone(), timeout),
            writers: (0..size).map(|_| Mutex::new(None)).collect(),
            aborted,
        });
        // higher ranks connect to lower ranks; this rank accepts from the higher ones
        let incoming = size - 1 - rank;
        let accept_shared = shared.clone();
        let accept = std::thread::Builder::new()
            .name("fllm-accept".into())
            .spawn(move || -> CommResult<()> {
                for _ in 0..incoming {
                    let (mut stream, _) = listener.accept().map_err(|e| io_error("accept", e))?;
                    let mut peer = [0u8; 8];
                    stream.read_exact(&mut peer).map_err(|e| io_error("handshake", e))?;
                    let peer = u64::from_le_bytes(peer) as usize;
                    if peer >= accept_shared.size || peer <= accept_shared.rank {
                        return Err(format!("unexpected connection from rank {peer}"));
                    }
                    match read_hello_tail(&mut stream) {
                        Some(protocol) if protocol == crate::parallel::ctx::PROTOCOL => {}
                        Some(protocol) => {
                            return Err(format!(
                                "rank {peer} speaks protocol {protocol}, this rank speaks protocol {}: start every rank from the same binary",
                                crate::parallel::ctx::PROTOCOL
                            ));
                        }
                        None => {
                            return Err(format!(
                                "rank {peer} runs an older build (it sent no protocol number): start every rank from the same binary (this rank speaks protocol {})",
                                crate::parallel::ctx::PROTOCOL
                            ));
                        }
                    }
                    // answer with our own tail: the connector waits for it (bounded)
                    let _ = stream.write_all(&hello_tail());
                    adopt(&accept_shared, peer, stream)?;
                }
                Ok(())
            })
            .map_err(|e| io_error("cannot start the accept thread", e))?;
        for peer in 0..rank {
            let address = String::from_utf8_lossy(&store.get(&format!("fabric/{group}/addr/{peer}"))?).into_owned();
            let mut stream = connect_retry(&address, timeout)?;
            let mut hello = (rank as u64).to_le_bytes().to_vec();
            hello.extend_from_slice(&hello_tail());
            stream.write_all(&hello).map_err(|e| io_error("handshake", e))?;
            // the acceptor answers with its tail at most HELLO_WAIT later: no
            // answer (an older build) or a different protocol refuses here,
            // before anything is loaded, instead of hanging in the start exchange
            match read_hello_tail(&mut stream) {
                Some(protocol) if protocol == crate::parallel::ctx::PROTOCOL => {}
                Some(protocol) => {
                    return Err(format!(
                        "rank {peer} speaks protocol {protocol}, this rank speaks protocol {}: start every rank from the same binary",
                        crate::parallel::ctx::PROTOCOL
                    ));
                }
                None => {
                    return Err(format!(
                        "rank {peer} runs an older build (it did not answer the protocol handshake): start every rank from the same binary (this rank speaks protocol {})",
                        crate::parallel::ctx::PROTOCOL
                    ));
                }
            }
            adopt(&shared, peer, stream)?;
        }
        accept.join().map_err(|_| "the accept thread panicked".to_owned())??;
        Ok(Arc::new(SocketFabric { shared }))
    }
}

fn connect_retry(address: &str, timeout: Duration) -> CommResult<TcpStream> {
    let deadline = Instant::now() + timeout;
    loop {
        match TcpStream::connect(address) {
            Ok(stream) => return Ok(stream),
            Err(e) if Instant::now() >= deadline => return Err(format!("cannot connect to {address}: {e}")),
            Err(_) => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

/// A machine that dies without closing its connections (power loss, frozen node) sends nothing. Keepalive probes notice it
/// after about a minute; the receive thread then closes the inbox, which ends the waits that have no deadline.
fn watch_peer(stream: &TcpStream) -> std::io::Result<()> {
    let probes = socket2::TcpKeepalive::new().with_time(Duration::from_secs(30)).with_interval(Duration::from_secs(10)).with_retries(3);
    socket2::SockRef::from(stream).set_tcp_keepalive(&probes)
}

/// Start the reader thread for `peer` and remember the write half.
fn adopt(shared: &Arc<SocketShared>, peer: usize, stream: TcpStream) -> CommResult<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(None);
    watch_peer(&stream).map_err(|e| io_error("keepalive", e))?;
    let mut reader = stream.try_clone().map_err(|e| io_error("clone socket", e))?;
    *shared.writers[peer].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stream);
    let shared = shared.clone();
    std::thread::Builder::new()
        .name(format!("fllm-recv-{peer}"))
        .spawn(move || loop {
            let mut head = [0u8; 12];
            if reader.read_exact(&mut head).is_err() {
                shared.inbox.close(peer);
                return;
            }
            let chan = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
            let len = u64::from_le_bytes([head[4], head[5], head[6], head[7], head[8], head[9], head[10], head[11]]) as usize;
            match read_exact_vec(&mut reader, len) {
                Ok(data) => shared.inbox.push(peer, chan, data),
                Err(_) => {
                    shared.inbox.close(peer);
                    return;
                }
            }
        })
        .map_err(|e| io_error("cannot start the receive thread", e))?;
    Ok(())
}

impl Fabric for SocketFabric {
    fn world_size(&self) -> usize {
        self.shared.size
    }
    fn world_rank(&self) -> usize {
        self.shared.rank
    }
    fn send(&self, dst: usize, chan: u32, data: Vec<u8>) -> CommResult<()> {
        if self.aborted() {
            return Err(super::fabric::ABORTED.into());
        }
        if dst == self.shared.rank {
            self.shared.inbox.push(dst, chan, data);
            return Ok(());
        }
        let writer = self.shared.writers.get(dst).ok_or_else(|| format!("rank {dst} is outside the world of {}", self.shared.size))?;
        let mut guard = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let stream = guard.as_mut().ok_or_else(|| format!("no connection to rank {dst}"))?;
        let mut frame = Vec::with_capacity(12 + data.len());
        frame.extend_from_slice(&chan.to_le_bytes());
        frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
        frame.extend_from_slice(&data);
        stream.write_all(&frame).map_err(|e| format!("send to rank {dst}: {e}"))
    }
    fn recv(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.shared.inbox.pop(src, chan)
    }
    fn recv_unbounded(&self, src: usize, chan: u32) -> CommResult<Vec<u8>> {
        self.shared.inbox.pop_unbounded(src, chan)
    }
    fn aborted(&self) -> bool {
        self.shared.aborted.load(Ordering::Relaxed)
    }
    fn abort(&self) {
        self.shared.aborted.store(true, Ordering::Relaxed);
        self.shared.inbox.wake_all();
        for writer in &self.shared.writers {
            if let Some(stream) = writer.lock().unwrap_or_else(std::sync::PoisonError::into_inner).as_ref() {
                let _ = stream.shutdown(std::net::Shutdown::Both);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::comm::mesh::MeshComm;
    use crate::comm::Communicator;

    #[test]
    fn the_store_hands_values_to_waiting_clients() {
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let reader_address = address.clone();
        let reader = std::thread::spawn(move || {
            let client = StoreClient::connect(&reader_address, Duration::from_secs(10)).unwrap();
            client.get("late/key").unwrap()
        });
        std::thread::sleep(Duration::from_millis(100));
        let writer = StoreClient::connect(&address, Duration::from_secs(10)).unwrap();
        writer.set("late/key", b"unique-id-bytes").unwrap();
        assert_eq!(reader.join().unwrap(), b"unique-id-bytes");
        let short = StoreClient::connect(&address, Duration::from_millis(300)).unwrap();
        assert!(short.get("never").unwrap_err().contains("timed out"));
    }

    #[test]
    fn four_ranks_over_loopback_sockets_run_collectives() {
        let size = 4;
        let store = TcpStore::serve("127.0.0.1:0").unwrap();
        let address = store.addr().to_string();
        let handles: Vec<_> = (0..size)
            .map(|rank| {
                let address = address.clone();
                std::thread::spawn(move || -> CommResult<Vec<f32>> {
                    let client = StoreClient::connect(&address, Duration::from_secs(20))?;
                    let fabric = SocketFabric::connect(&client, "t", rank, size, "127.0.0.1")?;
                    let comm = MeshComm::world(fabric, "socket");
                    let mut v: Vec<f32> = (0..9).map(|i| (rank * 10 + i) as f32).collect();
                    comm.all_reduce(&mut v)?;
                    let mut id = if rank == 0 { b"nccl-unique-id".to_vec() } else { Vec::new() };
                    comm.broadcast_bytes(&mut id, 0)?;
                    assert_eq!(id, b"nccl-unique-id");
                    let pair = comm.split(rank / 2, rank)?;
                    let mut p = [1.0f32];
                    pair.all_reduce(&mut p)?;
                    assert_eq!(p[0], 2.0);
                    comm.barrier()?;
                    Ok(v)
                })
            })
            .collect();
        for handle in handles {
            let v = handle.join().unwrap().unwrap();
            let expected: Vec<f32> = (0..9).map(|i| (0..size).map(|r| (r * 10 + i) as f32).sum()).collect();
            assert_eq!(v, expected);
        }
    }

    #[test]
    fn rendezvous_settings_are_validated() {
        assert!(RendezvousConfig::single_node().validate().is_ok());
        let bad = RendezvousConfig { nnodes: 2, node_rank: 2, master_addr: "a".into(), master_port: 1 };
        assert!(bad.validate().is_err());
        let missing = RendezvousConfig { nnodes: 2, node_rank: 1, master_addr: String::new(), master_port: 1 };
        assert!(missing.validate().unwrap_err().contains("--master-addr"));
    }

    #[test]
    fn a_connection_of_the_group_is_watched_by_keepalive() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(!socket2::SockRef::from(&stream).keepalive().unwrap());
        watch_peer(&stream).unwrap();
        assert!(socket2::SockRef::from(&stream).keepalive().unwrap());
    }

    /// A peer byte-for-byte like the build before the hello tail existed: writes
    /// only its 8-byte rank, then reads 12-byte frame heads (channel u32 + length
    /// u64) and the payload — so our tail becomes channel=2, length=magic, and its
    /// reader blocks waiting for ~1.18 GB. Nothing is answered, nothing closed.
    fn behave_like_the_older_build(stream: &mut TcpStream, rank: u64) {
        use std::io::Read as _;
        let mut got = [0u8; 8];
        if stream.read_exact(&mut got).is_err() {
            return;
        }
        let _ = rank;
        let mut head = [0u8; 12];
        if stream.read_exact(&mut head).is_err() {
            return;
        }
        let len = u64::from_le_bytes(head[4..12].try_into().unwrap()) as usize;
        let mut buf = vec![0u8; len.min(1 << 20)];
        let _ = stream.read_exact(&mut buf);
    }

    #[test]
    fn hello_tail_distinguishes_an_older_build() {
        // connector direction: we connect to an older build's acceptor. It reads
        // our rank, adopts the socket, and its reader takes our tail as a frame
        // head (channel = protocol, length = magic) and blocks for ~1.18 GB:
        // no tail ever comes back, so the bounded read gives None.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let peer = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            behave_like_the_older_build(&mut s, 1);
        });
        let mut conn = TcpStream::connect(addr).unwrap();
        let mut hello = (0u64).to_le_bytes().to_vec();
        hello.extend_from_slice(&hello_tail());
        conn.write_all(&hello).unwrap();
        let started = Instant::now();
        assert_eq!(read_hello_tail(&mut conn), None, "older acceptor must not answer");
        assert!(started.elapsed() >= HELLO_WAIT && started.elapsed() < HELLO_WAIT + Duration::from_secs(5));
        drop(conn); // the older build's reader now errors out of its frame head
        peer.join().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let mut hello = (1u64).to_le_bytes().to_vec();
            hello.extend_from_slice(&hello_tail());
            s.write_all(&hello).unwrap();
            std::thread::sleep(Duration::from_millis(200));
        });
        let (mut accepted, _) = listener.accept().unwrap();
        let mut rank = [0u8; 8];
        accepted.read_exact(&mut rank).unwrap();
        assert_eq!(u64::from_le_bytes(rank), 1);
        assert_eq!(read_hello_tail(&mut accepted), Some(crate::parallel::ctx::PROTOCOL));
        client.join().unwrap();

        // an older build: only the 8 rank bytes, then frames much later (after its
        // load) — the tail read times out and the peer counts as an older build
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let client = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(&(1u64).to_le_bytes()).unwrap();
            std::thread::sleep(Duration::from_secs(7));
        });
        let (mut accepted, _) = listener.accept().unwrap();
        let mut rank = [0u8; 8];
        accepted.read_exact(&mut rank).unwrap();
        let started = Instant::now();
        assert_eq!(read_hello_tail(&mut accepted), None);
        assert!(started.elapsed() >= HELLO_WAIT, "older peer must be given the hello window");
        client.join().unwrap();
    }
}
