/* dsp.js — in-browser replica of the MATLAB/Python DSP pipeline for the SEDS CEP.
   Designs both filters from the specifications and zero-phase filters the signals,
   exactly as s3_FIR.m / s4_IIR.m do (scipy equivalents, verified coefficient-by-coefficient). */
(function (global) {
  'use strict';

  /* ---------- FIR design: firwin(301, [0.5, 40], hamming, fs=300), pass_zero=false ---------- */
  function firwinBandpass(numtaps, f1, f2, fs) {
    var N = numtaps, alpha = (N - 1) / 2, h = new Float64Array(N), n, m, w;
    var sinc = function (x) { return x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x); };
    for (n = 0; n < N; n++) {
      m = n - alpha;
      w = 0.54 - 0.46 * Math.cos(2 * Math.PI * n / (N - 1)); // Hamming
      h[n] = ((2 * f2 / fs) * sinc(2 * f2 * m / fs) - (2 * f1 / fs) * sinc(2 * f1 * m / fs)) * w;
    }
    // scale: unity gain at the passband centre (scipy firwin behaviour)
    var fmid = 0.5 * (f1 + f2) / fs, s = 0;
    for (n = 0; n < N; n++) s += h[n] * Math.cos(2 * Math.PI * fmid * (n - alpha));
    for (n = 0; n < N; n++) h[n] /= s;
    return h;
  }

  /* ---------- lfilter_zi for an FIR filter (a = [1]): solves (I - A^T) zi = b[1:] ---------- */
  function lfilterZiFIR(b) {
    var ord = b.length - 1, zi = new Float64Array(ord), acc = 0, i;
    // (I - A^T) is upper bidiagonal for a=[1,...]: zi[i] = sum_{j>=i} b[j+1]
    for (i = ord - 1; i >= 0; i--) { acc += b[i + 1]; zi[i] = acc; }
    return zi;
  }

  /* ---------- Direct-form II transposed lfilter with initial state (scipy lfilter) ---------- */
  function lfilterFIR(b, x, zi) {
    var ord = b.length - 1, N = x.length, y = new Float64Array(N), z = new Float64Array(ord), n, i, xn, yn;
    if (zi) for (i = 0; i < ord; i++) z[i] = zi[i];
    for (n = 0; n < N; n++) {
      xn = x[n];
      yn = b[0] * xn + z[0];
      for (i = 0; i < ord - 1; i++) z[i] = b[i + 1] * xn + z[i + 1];
      z[ord - 1] = b[ord] * xn;
      y[n] = yn;
    }
    return y;
  }

  function oddExt(x, n) {
    var N = x.length, out = new Float64Array(N + 2 * n), i;
    for (i = 0; i < n; i++) out[i] = 2 * x[0] - x[n - i];
    for (i = 0; i < N; i++) out[n + i] = x[i];
    for (i = 0; i < n; i++) out[n + N + i] = 2 * x[N - 1] - x[N - 2 - i];
    return out;
  }

  /* ---------- filtfilt for the FIR filter (scipy: padtype 'odd', padlen = 3*len(b)) ---------- */
  function filtfiltFIR(b, x) {
    var padlen = 3 * b.length;
    var ext = oddExt(x, padlen);
    var zi = lfilterZiFIR(b), i;
    var ziF = new Float64Array(zi.length);
    for (i = 0; i < zi.length; i++) ziF[i] = zi[i] * ext[0];
    var y = lfilterFIR(b, ext, ziF);
    y = y.reverse();
    var ziB = new Float64Array(zi.length);
    for (i = 0; i < zi.length; i++) ziB[i] = zi[i] * y[0];
    y = lfilterFIR(b, y, ziB);
    y = y.reverse();
    return y.subarray(padlen, padlen + x.length);
  }

  /* ---------- buttord for this CEP's specs: wp=[0.5,40], ws=[0.1,60], rp=1, rs=40, fs=300 ---------- */
  function buttordBandpass(wp, ws, rp, rs, fs) {
    var warp = function (f) { return 2 * fs * Math.tan(Math.PI * f / fs); };
    var WP = [warp(wp[0]), warp(wp[1])], WS = [warp(ws[0]), warp(ws[1])];
    var B = WP[1] - WP[0], W0sq = WP[0] * WP[1];
    var ratio = function (W) { return Math.abs((W * W - W0sq) / (W * B)); };
    var Os = Math.min(ratio(WS[0]), ratio(WS[1]));
    var N = Math.ceil(Math.log((Math.pow(10, rs / 10) - 1) / (Math.pow(10, rp / 10) - 1)) / (2 * Math.log(Os)));
    // passband-exact prototype cutoff, mapped back to band edges
    var Oc = Math.pow(Math.pow(10, rp / 10) - 1, -1 / (2 * N));
    var disc = Math.sqrt(Math.pow(Oc * B, 2) + 4 * W0sq);
    var Wlo = (-Oc * B + disc) / 2, Whi = (Oc * B + disc) / 2;
    var unwarp = function (W) { return fs / Math.PI * Math.atan(W / (2 * fs)); };
    return { n: N, Wn: [unwarp(Wlo), unwarp(Whi)] };
  }

  /* ---------- butter(n, Wn, 'bandpass', fs) -> SOS, following scipy's zpk route ---------- */
  function butterSosBandpass(n, Wn, fs) {
    var warp = function (f) { return 2 * fs * Math.tan(Math.PI * f / fs); };
    var W1 = warp(Wn[0]), W2 = warp(Wn[1]);
    var B = W2 - W1, W0sq = W1 * W2, k, re, im;
    // analog low-pass prototype poles (unit cutoff), then bandpass transform s -> roots of s^2 - p*B*s + W0^2
    var poles = []; // analog, complex {r, i}
    for (k = 0; k < n; k++) {
      var ang = Math.PI / 2 + Math.PI * (2 * k + 1) / (2 * n);
      var pr = Math.cos(ang), pi = Math.sin(ang); // LP pole
      // solve s^2 - (p*B) s + W0^2 = 0 with p complex: s = [pB +- sqrt(pB^2 - 4 W0^2)]/2
      var aR = pr * B, aI = pi * B;
      var dR = aR * aR - aI * aI - 4 * W0sq, dI = 2 * aR * aI;
      var dMag = Math.sqrt(Math.sqrt(dR * dR + dI * dI));
      var dAng = 0.5 * Math.atan2(dI, dR);
      var sR = dMag * Math.cos(dAng), sI = dMag * Math.sin(dAng);
      poles.push({ r: (aR + sR) / 2, i: (aI + sI) / 2 });
      poles.push({ r: (aR - sR) / 2, i: (aI - sI) / 2 });
    }
    // bilinear transform s = 2fs (z-1)/(z+1):  z = (2fs + s)/(2fs - s)
    var fs2 = 2 * fs;
    var dpoles = poles.map(function (p) {
      var dR = fs2 - p.r, dI = -p.i, den = dR * dR + dI * dI;
      return { r: ((fs2 + p.r) * dR + p.i * dI) / den, i: (p.i * dR - (fs2 + p.r) * dI) / den };
    });
    // digital gain: k_d = B^n * prod(2fs - z_s)/prod(2fs - p_s); zeros: n at s=0 -> z=+1, n at s=inf -> z=-1
    // prod over finite zeros (s=0): (2fs)^n ; the s=inf zeros contribute via degree handling in bilinear_zpk:
    // k_d = k_a * (2fs)^(2n - 2n)... computed directly below by evaluating the analog/digital match at s=0-image:
    // Use the standard result: k_d = B^n * (2fs)^n / prod(2fs - p_s) * (2fs)^n / (2fs)^n -> evaluate numerically:
    var prodDen = { r: 1, i: 0 };
    poles.forEach(function (p) {
      var tR = fs2 - p.r, tI = -p.i;
      var nR = prodDen.r * tR - prodDen.i * tI, nI = prodDen.r * tI + prodDen.i * tR;
      prodDen = { r: nR, i: nI };
    });
    // zeros at s = 0 (n of them): prod (2fs - 0) = (2fs)^n ; zeros at infinity handled by scipy as z=-1 with no gain factor
    var kd = Math.pow(B, n) * Math.pow(fs2, n) / Math.sqrt(prodDen.r * prodDen.r + prodDen.i * prodDen.i);
    // zeros list: n at +1, n at -1 (real)
    var zeros = [];
    for (k = 0; k < n; k++) zeros.push({ r: 1, i: 0 });
    for (k = 0; k < n; k++) zeros.push({ r: -1, i: 0 });
    return zpk2sos(dpoles, zeros, kd);
  }

  /* Group roots into conjugate pairs; real roots are sorted and paired adjacently
     (the two real poles of the bandpass form one section, as in scipy). */
  function groupRoots(roots) {
    var reals = [], cplx = [], groups = [], i, j;
    roots.forEach(function (r) {
      if (Math.abs(r.i) < 1e-12) reals.push({ r: r.r, i: 0 });
      else cplx.push(r);
    });
    reals.sort(function (a, b) { return a.r - b.r; });
    for (i = 0; i + 1 < reals.length; i += 2) groups.push([reals[i], reals[i + 1]]);
    if (reals.length % 2 === 1) groups.push([reals[reals.length - 1]]);
    var used = new Array(cplx.length).fill(false);
    for (i = 0; i < cplx.length; i++) {
      if (used[i]) continue;
      var best = -1, bd = 1e100;
      for (j = 0; j < cplx.length; j++) {
        if (used[j] || j === i) continue;
        var d = Math.abs(cplx[j].r - cplx[i].r) + Math.abs(cplx[j].i + cplx[i].i);
        if (d < bd) { bd = d; best = j; }
      }
      groups.push([cplx[i], cplx[best]]);
      used[i] = true; used[best] = true;
    }
    return groups;
  }

  function polyFromGroup(g) {
    if (g.length === 1) return [1, -g[0].r];
    var p = g[0];
    if (Math.abs(p.i) < 1e-12 && Math.abs(g[1].i) < 1e-12) return [1, -(p.r + g[1].r), p.r * g[1].r];
    return [1, -2 * p.r, p.r * p.r + p.i * p.i];
  }
  function groupRadius(g) {
    var m = 0; g.forEach(function (p) { m = Math.max(m, Math.sqrt(p.r * p.r + p.i * p.i)); }); return m;
  }
  function groupDist(g1, g2) {
    // sum over zero members of the distance to the nearest pole member:
    // a (+1,+1) pair beats a (+1,-1) pair for poles near +1, and vice versa
    var d = 0;
    g2.forEach(function (b) {
      var m = 1e100;
      g1.forEach(function (a) { m = Math.min(m, Math.hypot(a.r - b.r, a.i - b.i)); });
      d += m;
    });
    return d;
  }

  /* scipy zpk2sos, pairing='nearest': pole groups are processed from the largest radius
     (closest to the unit circle) down, each taking the nearest remaining zero group;
     the returned sections are ordered by ascending pole radius, gain in section 0. */
  function zpk2sos(poles, zeros, gain) {
    var pg = groupRoots(poles), zg = groupRoots(zeros);
    zg.sort(function (a, b) {
      var ma = Math.max.apply(null, a.map(function (p) { return p.r; }));
      var mb = Math.max.apply(null, b.map(function (p) { return p.r; }));
      return ma - mb;
    });
    var proc = pg.slice().sort(function (a, b) { return groupRadius(b) - groupRadius(a); });
    var assigned = new Map();
    proc.forEach(function (pgrp) {
      var bi = 0, bd = 1e100;
      zg.forEach(function (zgrp, zi) { var d = groupDist(pgrp, zgrp); if (d < bd) { bd = d; bi = zi; } });
      assigned.set(pgrp, zg.splice(bi, 1)[0]);
    });
    var ordered = pg.slice().sort(function (a, b) { return groupRadius(a) - groupRadius(b); });
    var sections = ordered.map(function (pgrp) {
      var b = polyFromGroup(assigned.get(pgrp)), a = polyFromGroup(pgrp);
      while (b.length < 3) b.push(0);
      while (a.length < 3) a.push(0);
      return [b[0], b[1], b[2], a[0], a[1], a[2]];
    });
    for (var i = 0; i < 3; i++) sections[0][i] *= gain;
    return sections;
  }

  /* ---------- sosfilt_zi: per-section steady-state for a step input ---------- */
  function sosfiltZi(sos) {
    // scipy sosfilt_zi: each section's step steady-state, scaled by the cumulative
    // DC gain of the sections before it (its steady-state input level)
    var scale = 1;
    return sos.map(function (s) {
      var b0 = s[0], b1 = s[1], b2 = s[2], a1 = s[4], a2 = s[5];
      // solve (I - A^T) zi = B, A^T = [[-a1, 1], [-a2, 0]], B = [b1 - a1*b0, b2 - a2*b0]
      var m00 = 1 + a1, m01 = -1, m10 = a2, m11 = 1;
      var B0 = b1 - a1 * b0, B1 = b2 - a2 * b0;
      var det = m00 * m11 - m01 * m10;
      var zi = [scale * (B0 * m11 - m01 * B1) / det, scale * (m00 * B1 - B0 * m10) / det];
      scale *= (b0 + b1 + b2) / (1 + a1 + a2);
      return zi;
    });
  }

  /* ---------- sosfilt: zi entries are the literal per-section initial states
     (the caller scales sosfilt_zi by the signal's edge sample, as scipy does) ---------- */
  function sosfilt(sos, x, zi) {
    var y = Float64Array.from(x);
    for (var si = 0; si < sos.length; si++) {
      var s = sos[si], b0 = s[0], b1 = s[1], b2 = s[2], a1 = s[4], a2 = s[5];
      var z1 = zi ? zi[si][0] : 0, z2 = zi ? zi[si][1] : 0;
      var out = new Float64Array(y.length);
      for (var n = 0; n < y.length; n++) {
        var xn = y[n];
        var yn = b0 * xn + z1;
        var nz1 = b1 * xn - a1 * yn + z2;
        var nz2 = b2 * xn - a2 * yn;
        z1 = nz1; z2 = nz2;
        out[n] = yn;
      }
      y = out;
    }
    return y;
  }

  /* ---------- sosfiltfilt with padlen=0 (the port's IIR zero-phase filtering) ---------- */
  function sosfiltfilt(sos, x) {
    var zi = sosfiltZi(sos);
    var scaled = function (f) { return zi.map(function (z) { return [z[0] * f, z[1] * f]; }); };
    var y = sosfilt(sos, x, scaled(x[0]));
    var yr = Float64Array.from(y).reverse();
    y = sosfilt(sos, yr, scaled(yr[0]));
    return y.reverse();
  }

  /* ---------- metrics ---------- */
  function snrDb(clean, y) {
    var s = 0, e = 0, i;
    for (i = 0; i < clean.length; i++) { s += clean[i] * clean[i]; e += (clean[i] - y[i]) * (clean[i] - y[i]); }
    return 10 * Math.log10(s / e);
  }
  function rmse(clean, y) {
    var e = 0, i;
    for (i = 0; i < clean.length; i++) e += (clean[i] - y[i]) * (clean[i] - y[i]);
    return Math.sqrt(e / clean.length);
  }

  var api = {
    firwinBandpass: firwinBandpass, filtfiltFIR: filtfiltFIR, lfilterZiFIR: lfilterZiFIR,
    buttordBandpass: buttordBandpass, butterSosBandpass: butterSosBandpass,
    sosfiltZi: sosfiltZi, sosfilt: sosfilt, sosfiltfilt: sosfiltfilt,
    snrDb: snrDb, rmse: rmse,
    designFilters: function (fs) {
      var b = firwinBandpass(301, 0.5, 40, fs);
      var bo = buttordBandpass([0.5, 40], [0.1, 60], 1, 40, fs);
      var sos = butterSosBandpass(bo.n, bo.Wn, fs);
      return { b_fir: b, n_iir: bo.n, Wn: bo.Wn, sos: sos };
    }
  };
  global.SEDS_DSP = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
