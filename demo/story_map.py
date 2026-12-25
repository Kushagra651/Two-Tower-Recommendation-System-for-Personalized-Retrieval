STORY_MAP_HTML = """
<div style="font-family:'Inter',sans-serif;color:#E2E8F0;padding:8px 0;">
  <div style="margin-bottom:20px;">
    <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#5EEAD4;letter-spacing:0.14em;text-transform:uppercase;">Engineering Story Map</div>
    <div style="font-size:22px;font-weight:600;color:#F8FAFC;margin-top:4px;">From Inflated 1+99 Metrics to Honest Full-Catalog Retrieval</div>
    <div style="font-size:13px;color:#94A3B8;margin-top:4px;">How diagnosing popularity bias, fixing evaluation leaks, and running fair ablations shaped RecTower.</div>
  </div>

  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;">
    <div style="background:#131722;border:1px solid #232838;border-top:3px solid #EF4444;border-radius:10px;padding:16px;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#EF4444;">01 · INITIAL BASELINE</div>
      <div style="font-size:15px;font-weight:600;color:#F1F5F9;margin:6px 0;">Sampled 1+99 Trap</div>
      <div style="font-size:13px;color:#94A3B8;line-height:1.55;">
        Initial InfoNCE two-tower looked strong under sampled 1+99 eval, but collapsed to <strong style="color:#F8FAFC;">0.016 NDCG@10</strong> on full-catalog ranking (3,533 items) — worse than plain popularity.
      </div>
    </div>

    <div style="background:#131722;border:1px solid #232838;border-top:3px solid #F59E0B;border-radius:10px;padding:16px;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#F59E0B;">02 · ROOT CAUSE</div>
      <div style="font-size:15px;font-weight:600;color:#F1F5F9;margin:6px 0;">In-Batch Popularity Bias</div>
      <div style="font-size:13px;color:#94A3B8;line-height:1.55;">
        In-batch negatives penalize popular movies proportionally to batch frequency. Replaced 1+99 with full-catalog ranking and strict per-user leave-one-out splits.
      </div>
    </div>

    <div style="background:#131722;border:1px solid #232838;border-top:3px solid #5EEAD4;border-radius:10px;padding:16px;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#5EEAD4;">03 · LOGQ CORRECTION</div>
      <div style="font-size:15px;font-weight:600;color:#F1F5F9;margin:6px 0;">2.2x Full-Catalog Lift</div>
      <div style="font-size:13px;color:#94A3B8;line-height:1.55;">
        Added <code style="color:#5EEAD4;">-log(q_i)</code> correction to InfoNCE logits: lifted full-catalog NDCG@10 from 0.016 to <strong style="color:#5EEAD4;">0.0347 ± 0.0007</strong> (3 seeds), beating tuned BPR-MF (0.0315) and ItemKNN (0.0308).
      </div>
    </div>

    <div style="background:#131722;border:1px solid #232838;border-top:3px solid #A78BFA;border-radius:10px;padding:16px;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#A78BFA;">04 · HONEST ABLATION</div>
      <div style="font-size:15px;font-weight:600;color:#F1F5F9;margin:6px 0;">Loss &gt; Architecture</div>
      <div style="font-size:13px;color:#94A3B8;line-height:1.55;">
        Matrix Factorization trained with the exact same InfoNCE+logQ loss scored <strong style="color:#F8FAFC;">0.0404 ± 0.0018</strong> (~3 std higher on warm users). Loss mattered more than architecture.
      </div>
    </div>

    <div style="background:#131722;border:1px solid #232838;border-top:3px solid #38BDF8;border-radius:10px;padding:16px;">
      <div style="font-family:'JetBrains Mono',monospace;font-size:11px;color:#38BDF8;">05 · PRODUCTION SERVING</div>
      <div style="font-size:15px;font-weight:600;color:#F1F5F9;margin:6px 0;">FAISS + FastAPI (3.3 ms)</div>
      <div style="font-size:13px;color:#94A3B8;line-height:1.55;">
        Fixed cold-start leakage (ID dropout 0.15), audited 10 eval bugs, and served via FAISS IndexFlatIP + FastAPI with seen-item filtering: <strong style="color:#38BDF8;">3.3 ms retrieval p99</strong>, 24.7 ms HTTP p99, 24 pytest tests.
      </div>
    </div>
  </div>
</div>
"""
