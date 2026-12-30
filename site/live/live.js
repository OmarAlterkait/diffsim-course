// Draws the two live figures (ink and glass) from saved simulation results. No library is needed.
// Data: live/shapes.json and one .bin file per shape, written by tools/live/pack.py.
const HERE = new URL(".", import.meta.url);

// integers stored as second differences, low bytes before high bytes, gzip
async function unpack(name, m) {
  const r = await fetch(new URL(name + ".bin", HERE)); if (!r.ok) throw Error(name + " " + r.status);
  const b = new Uint8Array(await new Response(r.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const [F, H, W] = m.shape, n = F * H * W, S = H * W, q = new Int32Array(n), o = new Float32Array(n);
  for (let i = 0; i < n; i++) { const v = b[i] | b[n + i] << 8; q[i] = (v >>> 1) ^ -(v & 1); }
  for (let f = 0; f < F; f++) {
    const a = f * S;
    for (let i = W; i < S; i++) q[a + i] += q[a + i - W];
    for (let y = 0; y < H; y++) for (let x = 1; x < W; x++) q[a + y * W + x] += q[a + y * W + x - 1];
  }
  for (let i = 0; i < n; i++) o[i] = q[i] * m.scale;
  return o;
}
function program(gl,v,f){const p=gl.createProgram();for(const[t,s]of[[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){const h=gl.createShader(t);gl.shaderSource(h,"#version 300 es\nprecision highp float;precision highp int;precision highp sampler2D;precision highp sampler2DArray;\n"+s);gl.compileShader(h);if(!gl.getShaderParameter(h,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(h));gl.attachShader(p,h)}
 gl.linkProgram(p);if(!gl.getProgramParameter(p,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(p));const u={};for(let i=0;i<gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i++){const n=gl.getActiveUniform(p,i).name;u[n]=gl.getUniformLocation(p,n)}return{p,u}}
const QUAD="void main(){vec2 p=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);gl_Position=vec4(p,0,1);}";
const ease=x=>x<0?0:x>1?1:x*x*(3-2*x);

// Runs only while the figure is visible and playing. draw(shape, seconds) draws one moment;
// each shape takes `len` seconds, and `rest` is the moment at which it is complete.
function player(root, cv, count, len, rest, draw, resize) {
  let shape = 0, t = 0, last = 0, vis = false, raf = 0, dirty = true, q = 1, slow = 0;
  let on = !matchMedia("(prefers-reduced-motion: reduce)").matches; if (!on) t = rest;
  const bar = root.querySelector(".live-bar"), play = document.createElement("button"), dots = [];
  bar.append(play); play.type = "button";
  const label = () => { play.textContent = on ? "Pause" : "Play"; dots.forEach((d, i) => d.setAttribute("aria-pressed", i === shape)); };
  function size() {
    const d = Math.min(devicePixelRatio || 1, 1.5) * q;
    const w = Math.round(cv.clientWidth * d), h = Math.round(cv.clientHeight * d);
    if (w === cv.width && h === cv.height) return;                 // setting the size clears the picture
    cv.width = w; cv.height = h;
    if (cv.width && cv.height) { resize?.(); dirty = true; kick(); }
  }
  function tick(now) {
    raf = 0; if (!vis || !cv.width) return;
    const e = last ? now - last : 16; last = now;
    if (on) {
      t += Math.min(e, 60) / 1000;
      if (t >= len) { t = 0; shape = (shape + 1) % count(); label(); }
      slow = e > 30 ? slow + 1 : Math.max(0, slow - 1);            // slow computer: draw fewer pixels
      if (slow > 25 && q > .5) { q *= .8; slow = 0; size(); }
    }
    if (on || dirty) { draw(shape, t); dirty = false; }
    if (on) kick();
  }
  const kick = () => { if (!raf) raf = requestAnimationFrame(tick); };
  play.onclick = () => { on = !on; last = 0; label(); kick(); };
  new ResizeObserver(size).observe(cv);
  new IntersectionObserver(e => { vis = e[e.length - 1].isIntersecting; last = 0; if (vis) kick(); }).observe(root);
  label();
  return {
    add(name) {
      const i = dots.length, d = document.createElement("button"); d.type = "button"; d.className = "dot"; d.title = name; d.setAttribute("aria-label", "Show: " + name);
      d.onclick = () => { shape = i; t = on ? 0 : rest; dirty = true; last = 0; label(); kick(); };
      bar.insertBefore(d, play); dots.push(d); label();
    },
    still(i) { on = false; shape = i; t = rest; q = 1; size(); label(); draw(shape, t); },
    at(i, s) { on = false; shape = i; t = s; label(); draw(shape, t); },
  };
}

async function ink(root, cv, M) {
  const gl = cv.getContext("webgl2", { alpha: false, antialias: false }); if (!gl) throw Error("no WebGL2");
  const [F, H, W] = M.shapes[0].shape, NT = F, n = M.shapes.length;
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, gl.createTexture()); gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RG16F, W, H, F * n);
  for (const [a, b] of [["MIN_FILTER", "LINEAR"], ["MAG_FILTER", "LINEAR"], ["WRAP_S", "REPEAT"], ["WRAP_T", "REPEAT"]]) gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl["TEXTURE_" + a], gl[b]);
  async function load(i) {             // stream function -> velocity
    const s = await unpack(M.shapes[i].file, M.shapes[i]), uv = new Float32Array(F * H * W * 2);
    for (let f = 0; f < F; f++) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const g = (a, b) => s[f * H * W + ((y + a + H) % H) * W + (x + b + W) % W], k = 2 * (f * H * W + y * W + x);
      uv[k] = (8 * (g(1, 0) - g(-1, 0)) - (g(2, 0) - g(-2, 0))) / 12 * H; uv[k + 1] = -(8 * (g(0, 1) - g(0, -1)) - (g(0, 2) - g(0, -2))) / 12 * H;
    }
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, i * F, W, H, F, gl.RG, gl.FLOAT, uv);
  }
  // Every pixel is followed back through the flow to its place in the drop, which gives its colour.
  const P=program(gl,QUAD,`uniform sampler2DArray V;uniform vec2 res;uniform float t,R,glow;uniform int base,NT;out vec4 o;
vec2 vel(vec2 p,int k){return texture(V,vec3(p.x*.5,p.y,float(base+k))).xy;}
vec2 back(vec2 p,int k,float h){vec2 m=p-.5*h*vel(p,k);return p-h*vel(m,k);}
vec3 ramp(float x){vec3 c[6];
 c=vec3[6](vec3(1.,.90,.62),vec3(1.,.64,.27),vec3(.95,.32,.25),vec3(.72,.14,.38),vec3(.39,.12,.47),vec3(.93,.60,.62));
 x=clamp(x,0.,.9999)*5.;int i=int(x);float f=x-float(i);f=f*f*(3.-2.*f);return mix(c[i],c[i+1],f);}
void main(){vec2 p=(gl_FragCoord.xy-.5*res)/res.y*.95+vec2(1.,.5);float n=t*float(NT);int k=min(int(n),NT-1);float h=1./float(NT);
 p=back(p,k,(n-float(k))*h);for(int i=k-1;i>=0;i--)p=back(p,i,h);
 float r=length(p-vec2(1.,.5))/R,w=max(fwidth(r),1e-4),y=p.y*22.,s=fwidth(y);
 float a=1.-smoothstep(1.-w,1.+w*.5,r);
 float l=pow(.5+.5*cos(6.28318*y),3.);l=mix(l,.3125,smoothstep(.25,.7,s));
 float e=.5+.5*sin(6.28318*(p.y+.12)); vec3 lo=mix(vec3(.05,.17,.30),vec3(.17,.12,.34),e);
 vec3 bg=vec3(.017,.024,.048)+lo*l*.80; bg+=ramp(.45)*glow*.30*exp(-max(r-1.,0.)*7.);
 float bands=r*11.,bw=fwidth(bands),b=mix(.5+.5*cos(6.28318*bands),.5,smoothstep(.3,.8,bw));
 vec3 c=ramp(r)*(.80+.24*b); o=vec4(pow(mix(bg,c,a),vec3(.94)),1.);}`);
  const run = 6, hold = 3.6, back = 1.2; let ready = 1;
  await load(0);
  function draw(i, s) {
    const t = s < run ? s / run : s < run + hold ? 1 : 1 - ease((s - run - hold) / back), U = P.u;
    gl.viewport(0, 0, cv.width, cv.height); gl.useProgram(P.p); gl.uniform2f(U.res, cv.width, cv.height); gl.uniform1f(U.t, t); gl.uniform1f(U.R, M.shapes[i].R); gl.uniform1f(U.glow, .5); gl.uniform1i(U.base, i * NT); gl.uniform1i(U.NT, NT);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
  const p = player(root, cv, () => ready, run + hold + back, run + 1, draw); p.add(M.shapes[0].name);
  const rest = (async () => { for (let i = 1; i < n; i++) { await load(i); ready = i + 1; p.add(M.shapes[i].name); } })();
  return { ...p, rest };
}

async function glass(root, cv, M) {
  const gl = cv.getContext("webgl2", { alpha: false, antialias: false }); if (!gl) throw Error("no WebGL2");
  if (!gl.getExtension("EXT_color_buffer_float") && !gl.getExtension("EXT_color_buffer_half_float")) throw Error("no float target");
  const Q = M.shapes[0].shape[1], S = Q * Q, cur = new Float32Array(S), H = [new Float32Array(S)];
  const tex=(f,l)=>{const t=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,t);for(const a of["MIN","MAG"])gl.texParameteri(gl.TEXTURE_2D,gl[`TEXTURE_${a}_FILTER`],l?gl.LINEAR:gl.NEAREST);for(const a of"ST")gl.texParameteri(gl.TEXTURE_2D,gl["TEXTURE_WRAP_"+a],gl.CLAMP_TO_EDGE);return t};
const ht=tex(0,false);
const LIB=`uniform sampler2D hgt;uniform mat4 cam;uniform float D;const float Q=${Q-4}.;
float hs(uint n){n=(n<<13U)^n;n=n*(n*n*15731U+789221U)+1376312589U;return float(n&0x7fffffffU)/2147483647.;}
vec3 surf(vec2 p){vec2 u=p*Q+1.5,i=floor(u),t=u-i,q=1.-t;vec2 b[4]=vec2[4](q*q*q/6.,(3.*t*t*t-6.*t*t+4.)/6.,(-3.*t*t*t+3.*t*t+3.*t+1.)/6.,t*t*t/6.),d[4]=vec2[4](-q*q/2.,(3.*t*t-4.*t)/2.,(-3.*t*t+2.*t+1.)/2.,t*t/2.);
 vec3 s=vec3(0);for(int a=0;a<4;a++)for(int c=0;c<4;c++){float h=texelFetch(hgt,clamp(ivec2(i)+ivec2(a-1,c-1),ivec2(0),ivec2(Q+3.)),0).r;s+=h*vec3(d[a].x*b[c].y*Q,b[a].x*d[c].y*Q,b[a].x*b[c].y);}return s;}
vec2 land(vec2 p,vec2 s){float c=1./sqrt(1.+dot(s,s)),m=sqrt(max(1.-2.25*(1.-c*c),1e-3))-1.5*c;return p+D*m*c*s/(1.5+m*c);}
vec4 at(vec3 p){return cam*vec4(p,1);}`; /* p: x along the light (0 glass, D screen), y,z across */
const pts=program(gl,LIB+`uniform int n;uniform float w,ps;out vec3 c;void main(){int i=gl_VertexID;vec2 g=(vec2(i%n,i/n)+.5+.7*(vec2(hs(uint(i)),hs(uint(i)+7919U))-.5))/float(n);vec2 q=land(g,surf(g).xy)-.5;gl_Position=at(vec3(D,q));gl_PointSize=ps;float z=gl_Position.w;c=vec3(w/(z*z*z))*vec3(1.,.70,.36);}`,"in vec3 c;out vec4 o;void main(){o=vec4(c,1);}");
const ray=program(gl,LIB+`uniform int n;uniform float w;out vec3 c;void main(){int i=gl_VertexID/2;float e=float(gl_VertexID%2);vec2 g=vec2(hs(uint(i)+31U),hs(uint(i)*3U+977U));vec2 q=mix(g,land(g,surf(g).xy),e)-.5;gl_Position=at(vec3(D*e,q));c=vec3(w)*mix(vec3(.38,.50,.72),vec3(1.,.62,.32),e)*(.35+.65*e);}`,"in vec3 c;out vec4 o;void main(){o=vec4(c,1);}");
const pane=program(gl,LIB+`uniform int n;uniform float side;out vec3 N;out vec2 g;out vec3 pos;void main(){int k=gl_VertexID/6,j=gl_VertexID%6;ivec2 q=ivec2(k%n,k/n)+ivec2(j==1||j==2||j==4?1:0,j==2||j==4||j==5?1:0);g=vec2(q)/float(n);vec3 s=surf(g);N=normalize(vec3(1.,-s.xy*7.));pos=vec3(s.z,g-.5);gl_Position=at(pos);}`,
`in vec3 N;in vec2 g;in vec3 pos;uniform vec3 eye;out vec4 o;void main(){vec3 v=normalize(eye-pos),n=normalize(N);float sh=clamp(.5+(n.y+n.z)*.62,0.,1.);n=faceforward(n,-v,n);float f=pow(1.-abs(dot(n,v)),3.);vec3 r=reflect(-v,n);
 float a=pow(max(dot(r,normalize(vec3(-.55,-.60,.58))),0.),18.),b=pow(max(dot(r,normalize(vec3(-.75,.25,.50))),0.),6.);
 vec2 e=min(g,1.-g);float rim=1.-smoothstep(0.,.010,min(e.x,e.y));o=vec4(vec3(.012,.020,.032)+vec3(.30,.55,.75)*(.10*f+.16*b)+vec3(.85,.95,1.)*a*.55+vec3(.45,.68,.85)*rim*.55+vec3(.22,.42,.62)*sh*sh*.42,1);}`);
const blur=program(gl,QUAD,"uniform sampler2D a;uniform vec2 d;out vec4 o;void main(){vec2 r=vec2(textureSize(a,0)),p=gl_FragCoord.xy/r;if(d.x>9.){o=vec4(0);p=gl_FragCoord.xy*d.y/r;o=min(texture(a,p),8.);return;}vec4 s=vec4(0);float w=0.;for(int i=-12;i<=12;i++){float g=exp(-float(i*i)/50.);s+=g*texture(a,p+d*float(i)/r);w+=g;}o=s/w;}");
const comp=program(gl,QUAD,`uniform sampler2D a,b;uniform vec2 res;out vec4 o;void main(){vec2 p=gl_FragCoord.xy/res;vec3 c=texture(a,p).rgb+.32*texture(b,p).rgb;c=max(c-.012,0.);c=1.-exp(-1.35*c);vec2 q=p-vec2(.6,.5);vec3 bg=mix(vec3(.030,.040,.070),vec3(.012,.016,.030),smoothstep(0.,.75,length(q)));o=vec4(pow(c,vec3(.92))+bg,1);}`);
let A,B,C;function target(w,h){const t=tex(0,true);gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA16F,w,h,0,gl.RGBA,gl.HALF_FLOAT,null);const f=gl.createFramebuffer();gl.bindFramebuffer(gl.FRAMEBUFFER,f);gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,t,0);return{t,f,w,h}}
function resize(){for(const x of[A,B,C])if(x){gl.deleteTexture(x.t);gl.deleteFramebuffer(x.f)}const w=cv.width,h=cv.height;A=target(w,h);B=target(w>>2,h>>2);C=target(w>>2,h>>2)}
const sub=(a,b)=>a.map((x,i)=>x-b[i]),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),crs=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],nrm=a=>{const l=Math.hypot(...a);return a.map(x=>x/l)};
function camera(e,c,fl,asp,sx){const f=nrm(sub(c,e)),r=nrm(crs(f,[0,0,1])),u=crs(r,f),a=fl/asp,m=[a*r[0]+sx*f[0],fl*u[0],0,f[0],a*r[1]+sx*f[1],fl*u[1],0,f[1],a*r[2]+sx*f[2],fl*u[2],0,f[2]];return new Float32Array([...m,-a*dot(r,e)-sx*dot(f,e),-fl*dot(u,e),0,-dot(f,e)])}
  H.push(await unpack(M.shapes[0].file, M.shapes[0]));
  const move = 4.2, hold = 3.8; let round = 0, prev = -1, clock = 0;
  // From one finished plate to the next by blending the heights; the light is computed for every blend.
  function draw(i, s) {
    if (i !== prev) { if (prev >= 0) round = prev + 1; prev = i; }
    const a = H[round], b = H[i + 1], f = ease(s / move); for (let j = 0; j < S; j++) cur[j] = a[j] * (1 - f) + b[j] * f;
    s += i * (move + hold);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, ht); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, Q, Q, 0, gl.RED, gl.FLOAT, cur);
    const w=cv.width,h=cv.height,asp=w/h,nar=asp<1.4,sw=.08*Math.sin(6.2832*s/(M.shapes.length*(move+hold))),an=((nar?2.80:2.55))+sw,Dv=M.D,d=(nar?4.4:3.6),ctr=[Dv*((nar?.80:.60)),((nar?.12:.14)),0],eye=[ctr[0]-d*Math.cos(an),ctr[1]-d*Math.sin(an),ctr[2]+((nar?.75:.5))],fl=(nar?4.3:3.35),cam=camera(eye,ctr,fl,asp,0);
    gl.enable(gl.BLEND);gl.blendFunc(gl.ONE,gl.ONE);gl.bindFramebuffer(gl.FRAMEBUFFER,A.f);gl.viewport(0,0,w,h);gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);
 const use=p=>{gl.useProgram(p.p);gl.uniform1i(p.u.hgt,0);gl.uniformMatrix4fv(p.u.cam,false,cam);gl.uniform1f(p.u.D,Dv)};
 const n=cv.clientWidth<700?640:1024;use(pts);gl.uniform1i(pts.u.n,n);gl.uniform1f(pts.u.ps,2);const px=(fl*h/2)**2;gl.uniform1f(pts.u.w,.36*px*3.2/(n*n*4));gl.drawArrays(gl.POINTS,0,n*n);
 const m=26000;use(ray);gl.uniform1f(ray.u.w,.0045*h/720*(26000/m));gl.drawArrays(gl.LINES,0,2*m);
 use(pane);gl.uniform1i(pane.u.n,200);gl.uniform3f(pane.u.eye,...eye);gl.drawArrays(gl.TRIANGLES,0,200*200*6);
 gl.disable(gl.BLEND);const pass=(t,src,dx,dy)=>{gl.bindFramebuffer(gl.FRAMEBUFFER,t.f);gl.viewport(0,0,t.w,t.h);gl.useProgram(blur.p);gl.bindTexture(gl.TEXTURE_2D,src);gl.uniform1i(blur.u.a,0);gl.uniform2f(blur.u.d,dx,dy);gl.drawArrays(gl.TRIANGLES,0,3)};
 pass(B,A.t,10,4);pass(C,B.t,1,0);pass(B,C.t,0,1);
 gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);gl.useProgram(comp.p);gl.bindTexture(gl.TEXTURE_2D,A.t);gl.activeTexture(gl.TEXTURE1);gl.bindTexture(gl.TEXTURE_2D,B.t);gl.uniform1i(comp.u.a,0);gl.uniform1i(comp.u.b,1);gl.uniform2f(comp.u.res,w,h);gl.drawArrays(gl.TRIANGLES,0,3);gl.activeTexture(gl.TEXTURE0);
  }
  const p = player(root, cv, () => H.length - 1, move + hold, move + .5, draw, resize); p.add(M.shapes[0].name);
  const rest = (async () => { for (let i = 1; i < M.shapes.length; i++) { H.push(await unpack(M.shapes[i].file, M.shapes[i])); p.add(M.shapes[i].name); } })();
  return { ...p, rest };
}

const all = document.querySelectorAll("[data-live]");
if (all.length) {
  const meta = await (await fetch(new URL("shapes.json", HERE))).json();
  for (const root of all) {            // start when the figure is about to be seen; if anything fails, the picture stays
    const cv = root.querySelector("canvas"), k = root.dataset.live;
    new IntersectionObserver((e, o) => {
      if (!e[0].isIntersecting) return; o.disconnect();
      ({ ink, glass })[k](root, cv, meta[k]).then(p => { root.classList.add("on"); root.live = p; }, err => { console.warn("figure not drawn:", err.message); root.querySelector(".live-bar").remove(); });
    }, { rootMargin: "300px" }).observe(root);
  }
}
