import { Gauge } from "./widgets";

export function About() {
  return (
    <div className="layout">
      <section className="card raised">
        <h2>How it works</h2>
        <ol className="steps">
          <li>The image is decoded, rotated from its EXIF tag if needed, and flattened onto white if it has transparency.</li>
          <li>A 224 px center crop is taken. Images that are already about 256 px are cropped the same way as evaluation. Other sizes are resized so the short side is 256 first, which is not how training resized them.</li>
          <li>DINOv3-Small with LoRA scores that crop. F1 reads the CLS token. F2 reads the CLS token, four register tokens, and the average patch token. The number is an uncalibrated estimate.</li>
        </ol>
      </section>
      <section className="card raised">
        <h2>Limits</h2>
        <ul>
          <li>One dataset of about 256 px face images. Other generators, non-face photos, and heavy edits can fail.</li>
          <li>The strict zone is the threshold frozen on clean validation reals at a 1% false-alarm cap. The balanced zone was chosen on validation by maximizing true-positive rate minus false-positive rate.</li>
          <li>F1 and F2 were trained with the same budget. On this test set their clean AUC matches to well under 0.001. The results tab reads that from the files.</li>
          <li>Nothing here is a probability of truth, and nothing here is a determination about a real person.</li>
        </ul>
      </section>
      <section className="card raised">
        <h2>Privacy</h2>
        <p>This app binds to 127.0.0.1. Uploaded images stay in memory for the request. They are not written to disk and are not logged. There is no analytics and no request leaves this machine for the page itself.</p>
      </section>
    </div>
  );
}

export function Gallery() {
  return (
    <div className="layout">
      <section className="card raised">
        <h2>Raised card</h2>
        <p>Surfaces use two shadows, a hairline border, and a focus ring.</p>
        <button type="button" className="btn">Raised button</button>
        <button type="button" className="btn" aria-pressed="true">Pressed button</button>
      </section>
      <section className="card raised">
        <h2>Gauge</h2>
        <div className="gauge-wrap">
          <Gauge score={0.82} balanced={0.62} strict={0.97} zone="Uncertain, leans fake" />
        </div>
        <p className="zone uncertain_leans_fake">Uncertain, leans fake</p>
        <p className="zone likely_real">Likely real</p>
        <p className="zone likely_fake">Likely fake</p>
      </section>
      <section className="drop well"><strong>Inset drop zone</strong></section>
    </div>
  );
}
