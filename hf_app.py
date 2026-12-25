import gradio as gr
import spaces
import uvicorn
from fastapi.responses import HTMLResponse

from demo.story_map import STORY_MAP_HTML
from serving.app import app as fastapi_app


@spaces.GPU
def _gpu_noop():
    return None


LANDING_HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>RecTower · Two-Tower Retrieval System</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0B0E14; color: #E2E8F0; font-family: 'Inter', sans-serif; line-height: 1.5; }}
  .container {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }}
  .eyebrow {{ font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #5EEAD4; letter-spacing: 0.16em; text-transform: uppercase; }}
  h1 {{ font-size: 32px; font-weight: 700; color: #F8FAFC; margin: 8px 0 6px; letter-spacing: -0.02em; }}
  .sub {{ font-size: 14px; color: #94A3B8; max-width: 720px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 24px 0 28px; }}
  .kpi {{ background: #131722; border: 1px solid #232838; border-radius: 10px; padding: 14px 18px; }}
  .kpi-val {{ font-family: 'JetBrains Mono', monospace; font-size: 20px; font-weight: 700; color: #5EEAD4; }}
  .kpi-lbl {{ font-size: 12px; color: #64748B; margin-top: 2px; }}
  .panel {{ background: #131722; border: 1px solid #232838; border-radius: 12px; padding: 22px; margin-bottom: 28px; }}
  .panel-title {{ font-size: 16px; font-weight: 600; color: #F8FAFC; margin-bottom: 14px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  label {{ display: block; font-size: 11px; font-weight: 600; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; }}
  input, select {{ width: 100%; background: #171C29; border: 1px solid #232838; color: #F1F5F9; border-radius: 8px; padding: 10px 12px; font-size: 14px; outline: none; }}
  input:focus, select:focus {{ border-color: #5EEAD4; }}
  button {{ background: #5EEAD4; color: #0B0E14; border: none; border-radius: 8px; padding: 11px 22px; font-size: 14px; font-weight: 700; cursor: pointer; }}
  button:hover {{ background: #99F6E4; }}
  .meta {{ font-family: 'JetBrains Mono', monospace; font-size: 12px; color: #5EEAD4; margin: 16px 0 10px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }}
  th {{ text-align: left; color: #64748B; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; padding: 10px 12px; border-bottom: 1px solid #232838; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #1B2030; color: #E2E8F0; }}
  .mono {{ font-family: 'JetBrains Mono', monospace; color: #5EEAD4; }}
  .tag {{ display: inline-block; background: #171C29; border: 1px solid #232838; border-radius: 4px; padding: 2px 8px; font-size: 11px; color: #94A3B8; }}
</style>
</head>
<body>
<div class="container">
  <div class="eyebrow">RecTower · MovieLens-1M · FAISS + FastAPI</div>
  <h1>Two-Tower Retrieval System</h1>
  <p class="sub">In-batch InfoNCE with logQ popularity-bias correction, full-catalog ranking (3,533 items), and seen-item filtering.</p>

  <div class="kpis">
    <div class="kpi"><div class="kpi-val">0.0347</div><div class="kpi-lbl">Full-Catalog NDCG@10 (2.2x)</div></div>
    <div class="kpi"><div class="kpi-val">3.3 ms</div><div class="kpi-lbl">FAISS Retrieval p99</div></div>
    <div class="kpi"><div class="kpi-val">3,533</div><div class="kpi-lbl">Indexed Movies</div></div>
    <div class="kpi"><div class="kpi-val">24/24</div><div class="kpi-lbl">Pytest Suite</div></div>
  </div>

  <div class="panel">
    <div class="panel-title">Live FAISS Retrieval</div>
    <div class="grid">
      <div>
        <label>Mode</label>
        <select id="mode">
          <option value="known">Known User (MovieLens-1M)</option>
          <option value="cold">Cold-Start User (Demographics)</option>
        </select>
      </div>
      <div><label>User ID (1–6040)</label><input id="uid" type="number" value="1" min="1" max="6040" /></div>
      <div><label>Gender (Cold-Start)</label><select id="gender"><option value="M">M</option><option value="F">F</option></select></div>
      <div><label>Age (Cold-Start)</label><select id="age"><option value="1">Under 18</option><option value="18">18–24</option><option value="25" selected>25–34</option><option value="35">35–44</option><option value="45">45–49</option><option value="50">50–55</option><option value="56">56+</option></select></div>
      <div><label>Occupation (0–20)</label><input id="occ" type="number" value="7" min="0" max="20" /></div>
      <div><label>Top-K</label><input id="topk" type="number" value="10" min="1" max="20" /></div>
    </div>
    <button onclick="runQuery()">Retrieve Recommendations</button>
    <div id="meta" class="meta"></div>
    <div id="results"></div>
  </div>

  <div class="panel">
    {STORY_MAP_HTML}
  </div>
</div>

<script>
async function runQuery() {{
  const mode = document.getElementById('mode').value;
  const topk = parseInt(document.getElementById('topk').value || '10', 10);
  const body = mode === 'known'
    ? {{ user_id: parseInt(document.getElementById('uid').value || '1', 10), top_k: topk }}
    : {{ gender: document.getElementById('gender').value, age: parseInt(document.getElementById('age').value, 10), occupation: parseInt(document.getElementById('occ').value || '7', 10), top_k: topk }};
  document.getElementById('meta').textContent = 'Querying FAISS index...';
  try {{
    const res = await fetch('/recommend', {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(body) }});
    const data = await res.json();
    if (!res.ok) {{
      document.getElementById('meta').textContent = 'Error: ' + (data.detail || res.status);
      return;
    }}
    const latMs = Number(data.latency_ms ?? data.total_ms ?? data.retrieval_ms ?? 0);
    const modeLabel = data.user_mode ?? (data.user_id != null ? `user_id=${{data.user_id}}` : 'cold-start');
    document.getElementById('meta').textContent = `Mode: ${{modeLabel}} · Latency: ${{latMs.toFixed(2)}} ms · Returned: ${{(data.recommendations || []).length}} movies`;
    let html = '<table><thead><tr><th>#</th><th>Movie Title</th><th>Genres</th><th>Score</th></tr></thead><tbody>';
    (data.recommendations || []).forEach((r, i) => {{
      const sc = Number(r.score ?? 0);
      html += `<tr><td class="mono">${{i+1}}</td><td><strong>${{r.title}}</strong></td><td><span class="tag">${{r.genres}}</span></td><td class="mono">${{sc.toFixed(4)}}</td></tr>`;
    }});
    html += '</tbody></table>';
    document.getElementById('results').innerHTML = html;
  }} catch (err) {{
    document.getElementById('meta').textContent = 'Fetch error: ' + err.message;
  }}
}}
runQuery();
</script>
</body>
</html>
"""


@fastapi_app.get("/", response_class=HTMLResponse)
def index():
    return LANDING_HTML


with gr.Blocks() as demo:
    gr.Markdown("RecTower API")

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
