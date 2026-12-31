//! Readings of the operating system: processor time, memory, and the bytes this process read.
//!
//! Linux reads `/proc`, macOS and Windows ask the system through the declarations of `libc` and `windows-sys`.
//! The time of this process is counted in ticks of a hundredth of a second. Every function returns `None` when the system does not answer, never a zero in its place.
use super::CpuTimes;

#[cfg(target_os = "linux")]
mod system {
    use super::super::{parse_cpu_times, parse_meminfo, parse_process_read_bytes, parse_process_ticks, parse_vm_rss_kb};
    use super::{default_route_iface, sum_net_dev_selected};
    use super::{CpuTimes, Memory};

    fn read(path: &str) -> Option<String> {
        std::fs::read_to_string(path).ok()
    }
    pub fn cpu_times() -> Option<CpuTimes> {
        parse_cpu_times(&read("/proc/stat")?)
    }
    pub fn process_ticks() -> Option<u64> {
        parse_process_ticks(&read("/proc/self/stat")?)
    }
    pub fn process_read_bytes() -> Option<u64> {
        parse_process_read_bytes(&read("/proc/self/io")?)
    }
    /// Bytes in/out over the physical interfaces only (those with a `device` entry under
    /// `/sys/class/net`), with the names counted. Bridges and tunnels (`docker0`, `veth*`,
    /// `wg0`, `br-*`) carry the same bytes again and would double-count them. Without any
    /// physical interface (a container), the interface of the default route alone is
    /// counted; without a route, nothing is counted.
    pub fn network_bytes() -> Option<(u64, u64, Vec<String>)> {
        let dev = read("/proc/net/dev")?;
        let netdir = std::path::Path::new("/sys/class/net");
        let physical: Vec<String> = std::fs::read_dir(netdir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().join("device").exists())
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        if !physical.is_empty() {
            return sum_net_dev_selected(&dev, &physical);
        }
        let route_iface = read("/proc/net/route").and_then(|text| default_route_iface(&text));
        match route_iface {
            Some(iface) => sum_net_dev_selected(&dev, std::slice::from_ref(&iface)),
            None => None,
        }
    }
    pub fn hostname() -> Option<String> {
        read("/proc/sys/kernel/hostname").map(|s| s.trim().to_owned()).filter(|s| !s.is_empty())
    }
    pub fn memory() -> Memory {
        let (total, available) = parse_meminfo(&read("/proc/meminfo").unwrap_or_default());
        let resident = read("/proc/self/status").and_then(|s| parse_vm_rss_kb(&s)).map(|kib| kib * 1024);
        Memory { total, available, resident }
    }
}

#[cfg(target_os = "macos")]
// libc points to another crate for the Mach calls; its declarations stay correct
#[allow(deprecated)]
mod system {
    use super::{macos_physical_iface, CpuTimes, Memory};
    use std::mem::{size_of, zeroed};

    /// The port of this machine. Each call of `mach_host_self` takes another reference, so it is asked for once.
    fn host() -> libc::mach_port_t {
        static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
        // SAFETY: the call has no arguments and no preconditions
        *HOST.get_or_init(|| unsafe { libc::mach_host_self() })
    }

    pub fn cpu_times() -> Option<CpuTimes> {
        let mut processors: libc::natural_t = 0;
        let mut info: libc::processor_info_array_t = std::ptr::null_mut();
        let mut length: libc::mach_msg_type_number_t = 0;
        // SAFETY: the three results are valid for writing; the system allocates the array it returns
        let code = unsafe { libc::host_processor_info(host(), libc::PROCESSOR_CPU_LOAD_INFO, &mut processors, &mut info, &mut length) };
        if code != libc::KERN_SUCCESS || info.is_null() {
            return None;
        }
        // SAFETY: the system returned `length` integers at `info`
        let ticks = unsafe { std::slice::from_raw_parts(info, length as usize) };
        let (mut total, mut idle) = (0u64, 0u64);
        // the counters are unsigned, the array is declared with signed integers
        for processor in ticks.as_chunks::<{ libc::CPU_STATE_MAX as usize }>().0 {
            total += processor.iter().map(|t| u64::from(*t as u32)).sum::<u64>();
            idle += u64::from(processor[libc::CPU_STATE_IDLE as usize] as u32);
        }
        // SAFETY: gives back the array of this call; it is not read after this line
        unsafe { libc::vm_deallocate(libc::mach_task_self(), info as libc::vm_address_t, length as usize * size_of::<libc::integer_t>()) };
        (processors > 0).then_some(CpuTimes { total, idle })
    }

    pub fn process_ticks() -> Option<u64> {
        // SAFETY: rusage is plain data, and the call fills it
        let usage = unsafe {
            let mut usage: libc::rusage = zeroed();
            (libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0).then_some(usage)?
        };
        let micros = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
        Some((micros(usage.ru_utime) + micros(usage.ru_stime)) / 10_000)
    }

    fn process_usage() -> Option<libc::rusage_info_v2> {
        // SAFETY: the structure belongs to the version that is asked for, and the call fills it
        unsafe {
            let mut usage: libc::rusage_info_v2 = zeroed();
            let code = libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, (&raw mut usage).cast());
            (code == 0).then_some(usage)
        }
    }

    pub fn process_read_bytes() -> Option<u64> {
        process_usage().map(|u| u.ri_diskio_bytesread)
    }

    pub fn network_bytes() -> Option<(u64, u64, Vec<String>)> {
        // `getifaddrs` lists every interface; only AF_LINK entries carry the `if_data`
        // counters, and only physical interfaces count (`en*` wired/wireless, `pdp_ip*`
        // cellular): bridges and tunnels would count the same bytes again. The counters
        // are 32-bit and wrap at 4 GiB; the sampler unwraps them against its previous
        // reading (`unwrap32`), so a wrap reads as a small step, never a fall to zero.
        let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
        if unsafe { libc::getifaddrs(&mut head) } != 0 || head.is_null() {
            return None;
        }
        let (mut rx, mut tx, mut names) = (0u64, 0u64, Vec::new());
        let mut cur = head;
        while !cur.is_null() {
            // SAFETY: the list nodes and their data outlive the call; freed below
            unsafe {
                let node = &*cur;
                let link = !node.ifa_addr.is_null() && (*node.ifa_addr).sa_family as libc::c_int == libc::AF_LINK;
                if link && !node.ifa_name.is_null() && !node.ifa_data.is_null() && node.ifa_flags & libc::IFF_LOOPBACK as libc::c_uint == 0 {
                    let name = std::ffi::CStr::from_ptr(node.ifa_name).to_string_lossy().into_owned();
                    if macos_physical_iface(&name) {
                        let data = &*(node.ifa_data as *const libc::if_data);
                        if !names.contains(&name) {
                            names.push(name);
                        }
                        rx = rx.saturating_add(data.ifi_ibytes as u64);
                        tx = tx.saturating_add(data.ifi_obytes as u64);
                    }
                }
                cur = node.ifa_next;
            }
        }
        unsafe { libc::freeifaddrs(head) };
        (!names.is_empty()).then_some((rx, tx, names))
    }

    pub fn hostname() -> Option<String> {
        let mut name = [0u8; 256];
        let code = unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len()) };
        if code != 0 {
            return None;
        }
        let size = name.iter().position(|&b| b == 0).unwrap_or(name.len());
        String::from_utf8(name[..size].to_vec()).ok().filter(|s| !s.is_empty())
    }

    pub fn memory() -> Memory {
        let mut total = 0u64;
        let mut size = size_of::<u64>();
        // SAFETY: `hw.memsize` is a 64-bit number, and `size` says how much room there is
        let code = unsafe { libc::sysctlbyname(c"hw.memsize".as_ptr(), (&raw mut total).cast(), &mut size, std::ptr::null_mut(), 0) };
        // SAFETY: the count says how many integers the structure holds; the call fills at most that many
        let available = unsafe {
            let mut pages: libc::vm_statistics64 = zeroed();
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let code = libc::host_statistics64(host(), libc::HOST_VM_INFO64, (&raw mut pages).cast(), &mut count);
            let page = libc::sysconf(libc::_SC_PAGESIZE);
            // the free pages contain the ones that were read ahead; inactive pages are given back when memory is needed
            (code == libc::KERN_SUCCESS && page > 0).then(|| (u64::from(pages.free_count) + u64::from(pages.inactive_count)) * page as u64)
        };
        Memory { total: (code == 0 && total > 0).then_some(total), available, resident: process_usage().map(|u| u.ri_resident_size) }
    }
}

#[cfg(windows)]
mod system {
    use super::{CpuTimes, Memory};
    use std::mem::{size_of, zeroed};
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessIoCounters, GetProcessTimes, GetSystemTimes, IO_COUNTERS};

    /// Units of 100 ns.
    fn units(t: FILETIME) -> u64 {
        u64::from(t.dwHighDateTime) << 32 | u64::from(t.dwLowDateTime)
    }

    pub fn cpu_times() -> Option<CpuTimes> {
        // SAFETY: plain data, and the call fills all three
        let (idle, kernel, user) = unsafe {
            let (mut idle, mut kernel, mut user): (FILETIME, FILETIME, FILETIME) = zeroed();
            (GetSystemTimes(&mut idle, &mut kernel, &mut user) != 0).then_some((idle, kernel, user))?
        };
        // the kernel time contains the idle time
        Some(CpuTimes { total: units(kernel) + units(user), idle: units(idle) })
    }

    pub fn process_ticks() -> Option<u64> {
        // SAFETY: plain data, and the call fills all four; the handle of the own process needs no closing
        let (kernel, user) = unsafe {
            let (mut created, mut ended, mut kernel, mut user): (FILETIME, FILETIME, FILETIME, FILETIME) = zeroed();
            (GetProcessTimes(GetCurrentProcess(), &mut created, &mut ended, &mut kernel, &mut user) != 0).then_some((kernel, user))?
        };
        Some((units(kernel) + units(user)) / 100_000)
    }

    pub fn process_read_bytes() -> Option<u64> {
        // SAFETY: plain data, and the call fills it
        unsafe {
            let mut counters: IO_COUNTERS = zeroed();
            (GetProcessIoCounters(GetCurrentProcess(), &mut counters) != 0).then_some(counters.ReadTransferCount)
        }
    }

    pub fn network_bytes() -> Option<(u64, u64, Vec<String>)> {
        // `GetIfTable2` lists every interface with its byte counters. Only rows with the
        // HardwareInterface flag count (InterfaceAndOperStatusFlags bit 0): filter
        // drivers show each card several times. Loopback (24) and tunnel (131) types are
        // skipped as well, so the same bytes are never counted twice through a VPN.
        use windows_sys::Win32::NetworkManagement::IpHelper::{FreeMibTable, GetIfTable2, MIB_IF_TABLE2};
        let mut table: *mut MIB_IF_TABLE2 = std::ptr::null_mut();
        if unsafe { GetIfTable2(&mut table) } != 0 || table.is_null() {
            return None;
        }
        // SAFETY: rows are read through the struct's own array field (`Table` begins at
        // offset 8, after NumEntries and its padding - reading at offset 4 shifted every
        // row) and copied out before the table is freed.
        let (rx, tx, names) = unsafe {
            let rows = (*table).Table.as_ptr();
            let num = (*table).NumEntries as usize;
            let (mut rx, mut tx, mut names) = (0u64, 0u64, Vec::<String>::new());
            for i in 0..num {
                let row = &*rows.add(i);
                if row.InterfaceAndOperStatusFlags._bitfield & 0x1 == 0 {
                    continue;
                }
                // IF_TYPE_LOOPBACK = 24, IF_TYPE_TUNNEL = 131
                if row.Type == 24 || row.Type == 131 {
                    continue;
                }
                let len = row.Description.iter().position(|&c| c == 0).unwrap_or(row.Description.len());
                let name = String::from_utf16_lossy(&row.Description[..len]);
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
                rx = rx.saturating_add(row.InOctets);
                tx = tx.saturating_add(row.OutOctets);
            }
            (rx, tx, names)
        };
        // The table was allocated by iphlpapi; `FreeMibTable` is its free (IpHelper in
        // windows-sys 0.61). HeapFree on this memory is wrong and can damage the heap.
        unsafe {
            FreeMibTable(table as *const std::ffi::c_void);
        }
        (!names.is_empty()).then_some((rx, tx, names))
    }

    /// The computer name (`GetComputerNameW`); the buffer is sized by a first call with ten bytes of margin.
    pub fn hostname() -> Option<String> {
        let mut size: u32 = 0;
        unsafe { windows_sys::Win32::System::WindowsProgramming::GetComputerNameW(std::ptr::null_mut(), &mut size) };
        if size == 0 {
            return None;
        }
        let mut buf = vec![0u16; size as usize + 2];
        if unsafe { windows_sys::Win32::System::WindowsProgramming::GetComputerNameW(buf.as_mut_ptr(), &mut size) } == 0 {
            return None;
        }
        buf.truncate((size as usize).min(buf.len()));
        String::from_utf16(&buf).ok().filter(|s| !s.is_empty())
    }

    pub fn memory() -> Memory {
        // SAFETY: both structures carry their own size, which the calls check before they write
        let (machine, process) = unsafe {
            let mut machine = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..zeroed() };
            let mut process = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..zeroed() };
            let size = process.cb;
            (
                (GlobalMemoryStatusEx(&mut machine) != 0).then_some(machine),
                (K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, size) != 0).then_some(process),
            )
        };
        Memory { total: machine.map(|m| m.ullTotalPhys), available: machine.map(|m| m.ullAvailPhys), resident: process.map(|p| p.WorkingSetSize as u64) }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod system {
    use super::{CpuTimes, Memory};

    pub fn cpu_times() -> Option<CpuTimes> {
        None
    }
    pub fn process_ticks() -> Option<u64> {
        None
    }
    pub fn process_read_bytes() -> Option<u64> {
        None
    }
    pub fn network_bytes() -> Option<(u64, u64, Vec<String>)> {
        None
    }
    pub fn hostname() -> Option<String> {
        None
    }
    pub fn memory() -> Memory {
        Memory::default()
    }
}

/// Memory in bytes: of the machine, what a program can still get, and what this process holds.
#[derive(Debug, Clone, Copy, Default)]
pub struct Memory {
    pub total: Option<u64>,
    pub available: Option<u64>,
    pub resident: Option<u64>,
}

pub use system::{cpu_times, hostname, memory, network_bytes, process_read_bytes, process_ticks};

/// Whether a macOS interface name is a physical one (`en0` wired/wireless, `pdp_ip0`
/// cellular): bridges (`bridge*`), tunnels (`utun*`, `tun*`), loopback (`lo0`) and the
/// rest never count, so the same bytes are not summed twice.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn macos_physical_iface(name: &str) -> bool {
    name.starts_with("en") && name[2..].chars().all(|c| c.is_ascii_digit()) && name.len() > 2
        || name.starts_with("pdp_ip")
}

/// Fold one 32-bit macOS counter reading into a running 64-bit total: the forward
/// movement since the previous reading (wrapping subtraction) is added, so a wrap at
/// 4 GiB reads as the small step it is and never as a fall to zero. Pure, so the wrap
/// is tested on every system.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn unwrap32_fold(total: u64, previous: u32, current: u32) -> u64 {
    total.saturating_add(current.wrapping_sub(previous) as u64)
}

/// The interface of the default route in `/proc/net/route` (the line whose destination
/// is all zeros), or `None` when there is none.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn default_route_iface(route_text: &str) -> Option<String> {
    for line in route_text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 2 && cols[1] == "00000000" && !cols[0].is_empty() {
            return Some(cols[0].to_owned());
        }
    }
    None
}

/// Sum the counters of `/proc/net/dev` over the named interfaces only; `None` when none
/// of them had a usable line. The names found ride along.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn sum_net_dev_selected(text: &str, names: &[String]) -> Option<(u64, u64, Vec<String>)> {
    let mut rx = 0u64;
    let mut tx = 0u64;
    let mut found: Vec<String> = Vec::new();
    for line in text.lines() {
        let Some((name, rest)) = line.split_once(':') else { continue };
        let name = name.trim();
        if !names.iter().any(|n| n == name) {
            continue;
        }
        let cols: Vec<&str> = rest.split_whitespace().collect();
        if cols.len() < 9 {
            continue;
        }
        let (Ok(r), Ok(t)) = (cols[0].parse::<u64>(), cols[8].parse::<u64>()) else { continue };
        rx = rx.saturating_add(r);
        tx = tx.saturating_add(t);
        found.push(name.to_owned());
    }
    (!found.is_empty()).then_some((rx, tx, found))
}

/// Sum the receive/send byte counters of `/proc/net/dev` over every interface except
/// the loopback one; `None` when no usable line is found (a header-only file is not a reading).
pub(crate) fn sum_net_dev(text: &str) -> Option<(u64, u64)> {
    let mut rx = 0u64;
    let mut tx = 0u64;
    let mut found = false;
    for line in text.lines() {
        let Some((name, rest)) = line.split_once(':') else { continue };
        if name.trim() == "lo" {
            continue;
        }
        let cols: Vec<&str> = rest.split_whitespace().collect();
        if cols.len() < 9 {
            continue;
        }
        let (Ok(r), Ok(t)) = (cols[0].parse::<u64>(), cols[8].parse::<u64>()) else { continue };
        rx = rx.saturating_add(r);
        tx = tx.saturating_add(t);
        found = true;
    }
    found.then_some((rx, tx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// Runs on each system the tests run on: a wrong structure or a wrong unit gives values outside these bounds.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "macos", windows))]
    fn the_readings_of_this_machine_are_plausible() {
        let m = memory();
        let (total, available, resident) = (m.total.unwrap(), m.available.unwrap(), m.resident.unwrap());
        assert!((1 << 29..1 << 46).contains(&total), "{m:?}");
        assert!(available > 0 && available < total, "{m:?}");
        assert!((1 << 20..total).contains(&resident), "{m:?}");

        let block = vec![1u8; 64 << 20];
        let grown = memory().resident.unwrap();
        assert!(std::hint::black_box(&block).iter().all(|b| *b == 1));
        assert!(grown > 64 << 20, "a block of 64 MiB is in use, resident {grown}");

        let (cpu, ticks, start) = (cpu_times().unwrap(), process_ticks().unwrap(), Instant::now());
        while start.elapsed() < Duration::from_millis(600) {
            std::hint::black_box((0..10_000u64).sum::<u64>());
        }
        let (cpu_after, used, seconds) = (cpu_times().unwrap(), process_ticks().unwrap() - ticks, start.elapsed().as_secs_f64());
        let processors = std::thread::available_parallelism().unwrap().get() as f64;
        // one thread computed all the time; other tests of this process may add theirs, a busy machine may take some away
        assert!(used >= 6 && (used as f64) < seconds * 200.0 * processors + 10.0, "{used} ticks in {seconds} s");
        let share = super::super::cpu_utilisation_between(cpu, cpu_after).value.unwrap();
        assert!(share > 0.0 && share <= 100.0, "{share} % of {processors} processors, {cpu:?} to {cpu_after:?}");
        assert!(cpu_after.idle < cpu_after.total);

        let before = process_read_bytes();
        #[cfg(not(target_os = "linux"))] // a container may hide this file
        assert!(before.is_some());
        assert!(process_read_bytes() >= before);
    }
}
