// Copy buttons. A <pre data-copy> gets one automatically; a <button class="copy"
// data-target="id"> copies the element it names (the BibTeX block).
(function () {
  function copyText(text, button, idle) {
    function done(label) {
      button.textContent = label;
      setTimeout(function () { button.textContent = idle; }, 2000);
    }
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        function () { done("Copied"); },
        function () { done("Copy failed: select the text instead"); });
    } else {
      var area = document.createElement("textarea");
      area.value = text;
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); done("Copied"); }
      catch (e) { done("Copy failed: select the text instead"); }
      area.remove();
    }
  }

  document.querySelectorAll("button.copy[data-target]").forEach(function (button) {
    var idle = button.textContent;
    button.setAttribute("aria-live", "polite");
    button.addEventListener("click", function () {
      copyText(document.getElementById(button.dataset.target).innerText, button, idle);
    });
  });

  document.querySelectorAll("pre[data-copy]").forEach(function (pre) {
    var holder = document.createElement("div");
    holder.className = "snippet";
    pre.parentNode.insertBefore(holder, pre);
    holder.appendChild(pre);
    var button = document.createElement("button");
    button.type = "button";
    button.className = "copy";
    button.textContent = "Copy";
    button.setAttribute("aria-live", "polite");
    button.addEventListener("click", function () { copyText(pre.innerText, button, "Copy"); });
    holder.appendChild(button);
  });
})();


// "Watch an explanation form": scrub or play one HiLRP backward pass, then wipe-compare
// with Grad-CAM. The data are the measured values written by scripts/hilrp/web_flow_assets.py.
(function () {
  var root = document.getElementById("flow");
  if (!root) return;
  var DATA = {"bear": {"label": "brown bear", "prob": 0.918, "input": "bear_input.jpg", "gradcam": "bear_gradcam.png", "frames": [{"key": "final_7", "short": "Last stage", "title": "Class evidence at the last stage", "res": "7 × 7 tokens", "file": "bear_final_7.png", "sum": 0.982}, {"key": "stage3_in_7", "short": "Stage 4 input", "title": "Into stage 4", "res": "7 × 7 tokens", "file": "bear_stage3_in_7.png", "sum": 1.381}, {"key": "stage2_in_14", "short": "Stage 3 input", "title": "Into stage 3", "res": "14 × 14 tokens", "file": "bear_stage2_in_14.png", "sum": 1.5}, {"key": "stage1_in_28", "short": "Stage 2 input", "title": "Into stage 2", "res": "28 × 28 tokens", "file": "bear_stage1_in_28.png", "sum": 1.488}, {"key": "tokens_56", "short": "Patch tokens", "title": "Patch tokens", "res": "56 × 56 tokens", "file": "bear_tokens_56.png", "sum": 1.413}, {"key": "pixels", "short": "Pixels", "title": "Pixels", "res": "224 × 224 pixels", "file": "bear_pixels.png", "sum": 1.293}]}, "cats": {"label": "tabby", "prob": 0.268, "input": "cats_input.jpg", "gradcam": "cats_gradcam.png", "frames": [{"key": "final_7", "short": "Last stage", "title": "Class evidence at the last stage", "res": "7 × 7 tokens", "file": "cats_final_7.png", "sum": 0.976}, {"key": "stage3_in_7", "short": "Stage 4 input", "title": "Into stage 4", "res": "7 × 7 tokens", "file": "cats_stage3_in_7.png", "sum": 1.348}, {"key": "stage2_in_14", "short": "Stage 3 input", "title": "Into stage 3", "res": "14 × 14 tokens", "file": "cats_stage2_in_14.png", "sum": 1.493}, {"key": "stage1_in_28", "short": "Stage 2 input", "title": "Into stage 2", "res": "28 × 28 tokens", "file": "cats_stage1_in_28.png", "sum": 1.478}, {"key": "tokens_56", "short": "Patch tokens", "title": "Patch tokens", "res": "56 × 56 tokens", "file": "cats_tokens_56.png", "sum": 1.404}, {"key": "pixels", "short": "Pixels", "title": "Pixels", "res": "224 × 224 pixels", "file": "cats_pixels.png", "sum": 1.304}]}, "remote": {"label": "remote control", "prob": 0.017, "input": "remote_input.jpg", "gradcam": "remote_gradcam.png", "frames": [{"key": "final_7", "short": "Last stage", "title": "Class evidence at the last stage", "res": "7 × 7 tokens", "file": "remote_final_7.png", "sum": 0.946}, {"key": "stage3_in_7", "short": "Stage 4 input", "title": "Into stage 4", "res": "7 × 7 tokens", "file": "remote_stage3_in_7.png", "sum": 1.318}, {"key": "stage2_in_14", "short": "Stage 3 input", "title": "Into stage 3", "res": "14 × 14 tokens", "file": "remote_stage2_in_14.png", "sum": 1.474}, {"key": "stage1_in_28", "short": "Stage 2 input", "title": "Into stage 2", "res": "28 × 28 tokens", "file": "remote_stage1_in_28.png", "sum": 1.421}, {"key": "tokens_56", "short": "Patch tokens", "title": "Patch tokens", "res": "56 × 56 tokens", "file": "remote_tokens_56.png", "sum": 1.319}, {"key": "pixels", "short": "Pixels", "title": "Pixels", "res": "224 × 224 pixels", "file": "remote_pixels.png", "sum": 1.221}]}};
  var base = root.dataset.base;
  var img = root.querySelector(".flow-base");
  var layers = root.querySelector(".flow-layers");
  var ladder = root.querySelector(".flow-ladder");
  var slider = root.querySelector(".flow-slider");
  var play = root.querySelector(".flow-play");
  var out = {
    label: root.querySelector(".flow-label"), prob: root.querySelector(".flow-prob"),
    title: root.querySelector(".flow-title"), res: root.querySelector(".flow-res"),
    fill: root.querySelector(".flow-meter-fill"), value: root.querySelector(".flow-sum-value")
  };
  var wipe = document.getElementById("wipe");
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var current = null, frames = [], items = [], raf = null;

  function load(id) {
    var ex = DATA[id];
    current = ex;
    img.src = base + ex.input;
    layers.innerHTML = "";
    ladder.innerHTML = "";
    frames = ex.frames.map(function (f, i) {
      var el = new Image();
      el.src = base + f.file;
      el.alt = "";
      if (f.key === "pixels") el.className = "smooth";
      layers.appendChild(el);
      var li = document.createElement("li");
      li.innerHTML = "<span>" + f.short + "</span><small>" + f.res.split(" ")[0] + "×" + f.res.split(" ")[2] + "</small>";
      li.addEventListener("click", function () { stop(); slider.value = i; render(); });
      ladder.appendChild(li);
      return el;
    });
    items = ladder.querySelectorAll("li");
    out.label.textContent = ex.label;
    out.prob.textContent = "p = " + ex.prob.toFixed(2);
    if (wipe) {
      wipe.querySelector(".wipe-base").src = base + ex.input;
      wipe.querySelector(".wipe-left img").src = base + ex.gradcam;
      wipe.querySelector(".wipe-right img").src = base + ex.frames[ex.frames.length - 1].file;
    }
    render();
  }

  function render() {
    var v = parseFloat(slider.value), n = frames.length;
    var lo = Math.floor(v), t = v - lo;
    frames.forEach(function (el, i) {
      el.style.opacity = i === lo ? 1 - t : (i === lo + 1 ? t : 0);
    });
    var k = Math.min(n - 1, Math.round(v));
    var f = current.frames[k];
    items.forEach(function (li, i) {
      li.classList.toggle("on", i === k);
      li.classList.toggle("done", i < k);
    });
    // interpolate the measured sums between neighbouring frames
    var s = lo + 1 < n ? current.frames[lo].sum * (1 - t) + current.frames[lo + 1].sum * t : current.frames[lo].sum;
    out.title.textContent = f.title;
    out.res.textContent = f.res;
    out.value.textContent = s.toFixed(2);
    out.fill.style.width = Math.max(0, Math.min(100, s * 50)) + "%";
    slider.style.setProperty("--p", (v / (n - 1)) * 100 + "%");
    slider.setAttribute("aria-valuetext", f.title + ", " + f.res);
  }

  function stop() {
    if (raf) cancelAnimationFrame(raf);
    raf = null;
    play.textContent = "Play";
    play.setAttribute("aria-label", "Play the backward pass");
  }

  function start() {
    var max = frames.length - 1;
    if (parseFloat(slider.value) >= max) slider.value = 0;
    var from = parseFloat(slider.value), t0 = null, dur = 7000 * (1 - from / max);
    play.textContent = "Pause";
    play.setAttribute("aria-label", "Pause");
    function step(ts) {
      if (t0 === null) t0 = ts;
      var u = Math.min(1, (ts - t0) / dur);
      // pause briefly on each real frame: ease within every segment
      var pos = from + (max - from) * u, seg = Math.floor(pos), w = pos - seg;
      slider.value = seg + w * w * (3 - 2 * w);
      render();
      if (u < 1) raf = requestAnimationFrame(step); else stop();
    }
    raf = requestAnimationFrame(step);
  }

  play.addEventListener("click", function () { raf ? stop() : start(); });
  slider.addEventListener("input", function () { stop(); render(); });
  root.querySelectorAll(".flow-tabs button").forEach(function (b) {
    b.addEventListener("click", function () {
      root.querySelectorAll(".flow-tabs button").forEach(function (o) { o.setAttribute("aria-selected", o === b); });
      stop();
      load(b.dataset.ex);
      if (!reduce) { slider.value = 0; start(); }
    });
  });

  if (wipe) {
    var ws = wipe.querySelector(".wipe-slider");
    var setX = function () { wipe.style.setProperty("--x", ws.value + "%"); };
    ws.addEventListener("input", setX);
    setX();
  }

  load("bear");
  // play once when the section first scrolls into view
  if (!reduce && "IntersectionObserver" in window) {
    var seen = false;
    new IntersectionObserver(function (entries, obs) {
      if (!seen && entries[0].isIntersecting) { seen = true; obs.disconnect(); start(); }
    }, { threshold: 0.6 }).observe(root.querySelector(".flow-stage"));
  }
})();
