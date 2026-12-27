  // ---------- will it fit: the hint under Generate ----------
  // POST /ps5sd/v1/app/fit with the size of the run and its LoRAs; the server knows the model and what has
  // run since it loaded. A warning when the run may run out of memory, nothing when it fits. The page never
  // stops a run; the server refuses one whose LoRAs leave too little memory, and the hint says so first.
  var fitTimer = null, fitRevision = 0;

  function fitBody() {
    var f = getForm();
    var body = { width: f.w, height: f.h };
    if (st.video) body.video_frames = frames4k1(num('frames', 33, 5, 81));
    else if (f.hr.on && st.mode !== 'edit') body.hires = { enabled: true, scale: f.hr.scale };
    // a guide image has limits of its own (the ControlNet's memory); the image itself is not sent
    if (!st.video && st.mode === 'guide' && !!st.cn && !!st.cnModel) body.control = true;
    if (!st.video && st.mode === 'edit' && st.init) {
      if (refEdit()) {
        body.reference_count = st.init2 ? 2 : 1;
        body.reference_pixels = st.init.canvas.width * st.init.canvas.height;
        if (st.init2) body.reference_pixels += st.init2.canvas.width * st.init2.canvas.height;
      } else body.init_image = true;
    }
    // LoRAs that stay next to the weights may leave too little memory: such a run does not start
    var lb = loraBody(f);
    if (lb.length) body.lora = lb;
    return body;
  }

  function drawFit(data) {
    var warn = !!(data && data.verdict && data.verdict !== 'fits' && data.message);
    text($('fit-hint'), warn ? data.message : '');
    show('fit-hint', warn);
  }

  function checkFit() {
    fitTimer = null;
    var d = st.mdl;
    if (!d || !d.loaded || d.standby || st.sw) { drawFit(null); return; }
    var revision = fitRevision;
    req('POST', '/ps5sd/v1/app/fit', fitBody(), function (code, data) {
      if (revision === fitRevision) drawFit(code === 200 ? data : null);
    });
  }

  // after a change of the settings, the model, or a run that ended (what ran counts)
  function scheduleFit() {
    // A prior reply may arrive during the debounce delay or after a newer reply.
    fitRevision++;
    if (fitTimer) clearTimeout(fitTimer);
    fitTimer = setTimeout(checkFit, 400);
  }

  $('view-create').addEventListener('input', scheduleFit);
  $('view-create').addEventListener('change', scheduleFit);
