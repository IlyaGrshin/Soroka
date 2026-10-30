// App/Soroka/Views/OnboardingBackground.metal (sorokaStreaks) in WebGL2, dark appearance as in the onboarding.
const FRAG = `#version 300 es
precision highp float;
uniform vec2 size;
uniform float time;
uniform float dark;
uniform vec2 fade;  // CSS px over which the sky settles into the bar colors at the top and bottom, 0 off iOS
uniform vec3 edgeTop;
uniform vec3 edgeBottom;
out vec4 color;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), u.x),
             mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), u.x), u.y);
}
float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 3; i++) {
    v += a * noise(p);
    p = p * 2.03 + vec2(17.0, 9.0);
    a *= 0.5;
  }
  return v;
}
void main() {
  vec2 position = vec2(gl_FragCoord.x, size.y - gl_FragCoord.y); // SwiftUI: y grows downward
  vec2 uv = position / size.y;
  float t = time * 0.03;
  float h = clamp(uv.y * 0.8 + (1.0 - position.x / size.x) * 0.35, 0.0, 1.0);
  vec3 c = mix(vec3(0.05, 0.11, 0.30), vec3(0.20, 0.33, 0.62), h);
  float angle = 0.38;
  vec2 q = vec2(cos(angle) * uv.x - sin(angle) * uv.y, sin(angle) * uv.x + cos(angle) * uv.y);
  float warp = fbm(vec2(q.x * 0.9 - t, q.y * 1.4 + t * 0.6));
  vec2 s = vec2(q.x * 0.95 - t * 2.0, q.y * 2.3 + warp * 0.35);
  float wisps = fbm(s) * 0.75 + fbm(s * vec2(1.4, 1.6) + vec2(t, 5.3)) * 0.25;
  float cloud = smoothstep(0.33, 0.68, wisps);
  vec2 s2 = vec2(q.x * 0.35 - t * 1.1, q.y * 2.0 - warp * 0.8 + 9.0);
  float haze = smoothstep(0.40, 0.85, fbm(s2));
  c = mix(c, vec3(0.42, 0.52, 0.78), haze * 0.12);
  c = mix(c, vec3(0.70, 0.78, 0.95), cloud * 0.55);
  if (dark < 0.5) c = mix(c, c * 1.12, 0.5);
  if (fade.x > 0.0) {
    c = mix(edgeTop, c, smoothstep(0.0, fade.x, position.y));
    c = mix(edgeBottom, c, smoothstep(0.0, fade.y, size.y - position.y));
  }
  float g = hash21(floor(gl_FragCoord.xy)) - 0.5;
  c += g * 0.015;
  color = vec4(c, 1.0);
}`;
const VERT = `#version 300 es
in vec2 p;
void main() { gl_Position = vec4(p, 0.0, 1.0); }`;

(function sky() {
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const canvas = document.getElementById("sky");
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "low-power" });
  if (!gl) { canvas.remove(); return; } // the CSS gradient on <body> stays
  const shader = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  };
  const program = gl.createProgram();
  try {
    gl.attachShader(program, shader(gl.VERTEX_SHADER, VERT));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, FRAG));
  } catch (e) { canvas.remove(); return; }
  gl.linkProgram(program);
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  const uSize = gl.getUniformLocation(program, "size");
  const uTime = gl.getUniformLocation(program, "time");
  gl.uniform1f(gl.getUniformLocation(program, "dark"), 1);
  // Safari on iOS paints its bars in the .edge colors (site.css); the sky fades into them next to the bars.
  if (CSS.supports("-webkit-touch-callout", "none")) {
    const style = getComputedStyle(document.documentElement);
    const rgb = (name) => {
      const hex = style.getPropertyValue(name).trim().slice(1);
      return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
    };
    gl.uniform2f(gl.getUniformLocation(program, "fade"), 140, 100);
    gl.uniform3fv(gl.getUniformLocation(program, "edgeTop"), rgb("--edge-top"));
    gl.uniform3fv(gl.getUniformLocation(program, "edgeBottom"), rgb("--edge-bottom"));
  }

  // The clouds are soft: the canvas renders at CSS pixels (no Retina multiple) and the browser scales it up.
  function resize() {
    const w = Math.max(1, Math.round(canvas.clientWidth)), h = Math.max(1, Math.round(canvas.clientHeight));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w; canvas.height = h;
      gl.viewport(0, 0, w, h);
    }
    gl.uniform2f(uSize, w, h);
  }
  // ShaderClock: time only moves forward in small steps, so after the tab was hidden the clouds carry on from
  // where they were instead of racing to catch up.
  let elapsed = 0, last = null, lastDraw = 0;
  function frame(now) {
    if (last !== null) elapsed += Math.min(Math.max((now - last) / 1000, 0), 1 / 20);
    last = now;
    if (now - lastDraw >= 1000 / 30 - 2) { // 30 fps is plenty for clouds this slow
      lastDraw = now;
      resize();
      gl.uniform1f(uTime, elapsed);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
    if (!reduceMotion) requestAnimationFrame(frame);
  }
  addEventListener("resize", () => { if (reduceMotion) requestAnimationFrame(frame); });
  requestAnimationFrame(frame);
})();
