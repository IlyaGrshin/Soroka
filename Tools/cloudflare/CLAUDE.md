# Cloudflare Workers

- Workers: `Tools/cloudflare/nest-worker` (soroka-nest: HMAC + custom UA, models; POST /t/v1 opt-in technical metrics →
  Analytics Engine; POST /t/android/v1 the same from Android → dataset `soroka_android`; POST /support/v1 support reports the user sends → Telegram as files; `node --test test/*.test.mjs`) and `Tools/cloudflare/site-worker` (soroka.ilyagrshn.com: the
  static landing in `public/`, `/` Russian and `/en/` English, the onboarding's sky shader and dictation ported to
  WebGL2/JS in `sky.js`/`dictation.js`, version and «Что нового» (the stable releases' `Soroka-<ver>{,.en}.md` notes) injected from the appcast; `/download`: latest DMG by appcast, `/android`: latest APK by `android/latest.json`, `/ios`: redirect to the TestFlight public link; link-preview bots get a page with Open Graph tags at both, `previews`; on a phone `landing.js` puts that phone's app in place of the Mac download from the page's `<template data-phone>`, with the number of languages that app has).
  Deploy with `npx wrangler@latest deploy` from the directory.
