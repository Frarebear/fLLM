// ==========================================================================
// Settings > Runtime: how freely the app works — the turbo switch.
//  - turbo: no permission questions at all; the switch is red because it is meant to be loud
// ==========================================================================

    (function runtimeSettings() {
      const nav = document.getElementById('settingsMenuNav');
      const content = document.querySelector('.settings-content-scroll');
      if (!nav || !content) return;

      const button = document.createElement('button');
      button.className = 'settings-nav-btn';
      button.dataset.spane = 'runtime';
      button.innerHTML = '<svg viewBox="0 0 24 24" class="icon"><path d="M13 2 4 14h6l-1 8 9-12h-6l1-8z"/></svg><span>Runtime</span>';
      nav.appendChild(button);

      const pane = document.createElement('div');
      pane.className = 'settings-pane';
      pane.id = 'spane-runtime';
      pane.innerHTML =
        '<div class="app-card" style="border:1px solid var(--destructive,#d33);">' +
        '<div class="app-card-title" style="color:var(--destructive,#d33);">Turbo</div>' +
        '<div class="app-item-desc" style="margin-bottom:10px;">No permission questions at all: every tool call runs, and nothing stops to ask. Meant for a machine you trust and work you can throw away. Deny rules are ignored too, because that is what “no restrictions” means — turn it off again when the job is done.</div>' +
        '<label style="display:flex;gap:8px;align-items:center;font-size:13px;"><input type="checkbox" id="rtTurbo"> Enable turbo</label>' +
        '<div class="app-item-desc mono" id="rtStatus" style="margin-top:8px;font-size:11px;"></div>' +
        '</div>';
      content.appendChild(pane);

      const say = (text) => { pane.querySelector('#rtStatus').textContent = text || ''; };

      function show(data) {
        pane.querySelector('#rtTurbo').checked = Boolean(data.turbo);
        say(data.turbo ? 'Turbo is on: no questions.' : '');
        document.body.dataset.turbo = data.turbo ? '1' : '0';
      }

      async function load() {
        try {
          const res = await apiFetch('/api/studio/runtime');
          show(await res.json());
        } catch (e) {
          say('Could not read the setting: ' + ((e && e.message) || e));
        }
      }

      async function save(body) {
        try {
          const res = await apiFetch('/api/studio/runtime', { method: 'POST', body });
          const data = await res.json().catch(() => ({}));
          if (!res.ok) { say((data.error && data.error.message) || 'Could not save it.'); return; }
          show(data);
          if (typeof window.fllmRuntimeChanged === 'function') window.fllmRuntimeChanged(data);
          say('Saved.');
        } catch (e) {
          say('Could not save it: ' + ((e && e.message) || e));
        }
      }

      pane.querySelector('#rtTurbo').addEventListener('change', async (e) => {
        if (e.target.checked && !await confirmDialog('Turbo removes every permission question. Continue?')) {
          e.target.checked = false;
          return;
        }
        save({ turbo: e.target.checked });
      });

      load();
    })();
