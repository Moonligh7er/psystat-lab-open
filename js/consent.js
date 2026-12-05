/*
 * Cookie / analytics consent banner (shared by the app shell and the static
 * site). Stores the choice in localStorage `psystat_cookie_consent`
 * ('accepted' | 'rejected') and fires a `psystat:consent` window event so the
 * app can start analytics only after the user accepts.
 *
 * No inline scripts or inline event handlers: the site CSP forbids them.
 */
(function () {
  var KEY = 'psystat_cookie_consent';

  function stored() {
    try { return window.localStorage.getItem(KEY); } catch (e) { return 'unavailable'; }
  }

  function decide(value) {
    try { window.localStorage.setItem(KEY, value); } catch (e) { /* ignore */ }
    var el = document.getElementById('cookie-consent');
    if (el && el.parentNode) el.parentNode.removeChild(el);
    try {
      window.dispatchEvent(new CustomEvent('psystat:consent', { detail: value }));
    } catch (e) { /* old browsers */ }
  }

  function button(id, label, value) {
    var b = document.createElement('button');
    b.type = 'button';
    b.id = id;
    b.textContent = label;
    b.addEventListener('click', function () { decide(value); });
    return b;
  }

  function show() {
    if (stored() || document.getElementById('cookie-consent')) return;

    if (!document.getElementById('cookie-consent-style')) {
      // A stylesheet link, not injected <style> text, so the CSP needs no 'unsafe-inline'.
      var s = document.createElement('link');
      s.id = 'cookie-consent-style';
      s.rel = 'stylesheet';
      s.href = '/css/consent.css';
      document.head.appendChild(s);
    }

    var d = document.createElement('div');
    d.id = 'cookie-consent';
    d.setAttribute('role', 'region');
    d.setAttribute('aria-label', 'Cookie consent');

    var text = document.createElement('span');
    text.appendChild(document.createTextNode('We use cookies for analytics. See our '));
    var link = document.createElement('a');
    link.href = '/privacy.html#cookies';
    link.textContent = 'Privacy Policy';
    text.appendChild(link);
    text.appendChild(document.createTextNode('.'));

    var buttons = document.createElement('div');
    buttons.className = 'cookie-consent-buttons';
    buttons.appendChild(button('cookie-reject', 'Reject', 'rejected'));
    buttons.appendChild(button('cookie-accept', 'Accept', 'accepted'));

    d.appendChild(text);
    d.appendChild(buttons);
    // Keep the banner hidden until its stylesheet has loaded, so it never flashes unstyled.
    var sheet = document.getElementById('cookie-consent-style');
    if (sheet && !sheet.sheet) {
      d.hidden = true;
      var reveal = function () { d.hidden = false; };
      sheet.addEventListener('load', reveal);
      sheet.addEventListener('error', reveal);
    }
    document.body.appendChild(d);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', show);
  } else {
    show();
  }
})();
