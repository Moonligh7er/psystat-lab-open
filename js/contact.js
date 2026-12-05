/*
 * Contact page (contact.html): preselects the topic from ?topic=..., keeps the Formspree
 * _subject in step with it, prefills a template for some topics, and sends the form with
 * fetch so the visitor stays on the page. Without JavaScript the form still posts normally.
 * Only the topic name ever goes in the URL, never anything the visitor types.
 */
(function () {
  var form = document.getElementById('contactForm');
  if (!form) return;
  var topic = document.getElementById('contactTopic');
  var subject = document.getElementById('contactSubject');
  var hint = document.getElementById('topicHint');
  var message = document.getElementById('contactMessage');
  var status = document.getElementById('contactStatus');
  var submit = document.getElementById('contactSubmit');

  var HINTS = {
    privacy: 'Please give the email address on your account and say what you would like: a copy of your data, a correction, or something else.',
    deletion: 'You can also delete your account yourself in Settings. If you write to us, give the email address on your account.',
    security: 'Please describe what you saw and when. Don’t include passwords or other secrets.',
    billing: 'Please give the email address you paid with and roughly when you paid.',
    educators: 'Please include your institution, course title, expected enrollment, and semester.',
    testimonial: 'Thank you! We will show you the final wording before anything goes live.',
  };

  var TEMPLATES = {
    testimonial: [
      'A short quote you are happy for us to use (1–3 sentences):',
      '',
      '',
      'How you would like to be credited:',
      '  Name (or handle): ',
      '  Role / title: ',
      '  Institution or organisation: ',
      '  Link (ORCID, lab page, etc.), optional: ',
    ].join('\n'),
    educators: [
      'Institution: ',
      'Course title: ',
      'Expected enrollment: ',
      'Semester: ',
    ].join('\n'),
  };

  function label() {
    var opt = topic.options[topic.selectedIndex];
    return opt ? opt.text : 'Contact';
  }

  var lastTemplate = '';
  function update() {
    subject.value = 'PsyStat Lab — ' + label();
    var h = HINTS[topic.value];
    hint.textContent = h || '';
    hint.hidden = !h;
    var t = TEMPLATES[topic.value] || '';
    // Swap the template only while the visitor hasn't written anything of their own.
    if (message.value === '' || message.value === lastTemplate) {
      message.value = t;
      lastTemplate = t;
    }
  }

  var wanted = new URLSearchParams(window.location.search).get('topic');
  if (wanted) {
    for (var i = 0; i < topic.options.length; i++) {
      if (topic.options[i].value === wanted) { topic.selectedIndex = i; break; }
    }
  }
  topic.addEventListener('change', update);
  update();

  form.addEventListener('submit', function (e) {
    if (!window.fetch || !window.FormData) return; // plain POST fallback
    e.preventDefault();
    status.className = 'contact-status';
    status.textContent = 'Sending…';
    submit.disabled = true;
    fetch(form.action, { method: 'POST', body: new FormData(form), headers: { Accept: 'application/json' } })
      .then(function (r) {
        if (!r.ok) throw new Error('status ' + r.status);
        form.reset();
        lastTemplate = '';
        update();
        status.className = 'contact-status ok';
        status.textContent = 'Thanks, your message was sent. We’ll reply by email.';
      })
      .catch(function () {
        status.className = 'contact-status err';
        status.textContent = 'Sorry, that didn’t send. Please try again in a moment.';
      })
      .then(function () { submit.disabled = false; });
  });
})();
