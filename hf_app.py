import gradio as gr
import spaces
import uvicorn

from demo.story_map import STORY_MAP_HTML
from serving.app import app as fastapi_app, recommend
from serving.schemas import RecommendRequest

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

body, .gradio-container {
    background: #0B0E14 !important;
    color: #E2E8F0 !important;
    font-family: 'Inter', sans-serif !important;
    overflow-x: hidden !important;
}
.hero-wrap {
    padding: 20px 0 18px 0;
    border-bottom: 1px solid #232838;
    margin-bottom: 16px;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #5EEAD4;
    letter-spacing: 0.16em;
    text-transform: uppercase;
}
.hero-title {
    font-size: 28px;
    font-weight: 600;
    color: #F8FAFC;
    margin: 6px 0;
}
.hero-sub { font-size: 13px; color: #94A3B8; }
.kpi-row { display: flex; gap: 12px; margin-top: 14px; flex-wrap: wrap; }
.kpi-card {
    background: #131722;
    border: 1px solid #232838;
    border-radius: 8px;
    padding: 10px 16px;
    min-width: 140px;
}
.kpi-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 16px;
    font-weight: 600;
    color: #5EEAD4;
}
.kpi-lbl { font-size: 11px; color: #64748B; }
"""


@spaces.GPU
def _gpu_noop():
    return None


def run_recommend(mode: str, user_id: int, gender: str, age: int, occupation: int, top_k: int):
    try:
        if mode == "Known User (MovieLens-1M)":
            req = RecommendRequest(user_id=int(user_id), top_k=int(top_k))
        else:
            req = RecommendRequest(
                user_id=None,
                gender=gender,
                age=int(age),
                occupation=int(occupation),
                top_k=int(top_k),
            )
        res = recommend(req)
        rows = [
            f"| {i} | **{item.title}** | `{item.genres}` | `{item.score:.4f}` |"
            for i, item in enumerate(res.recommendations, 1)
        ]
        header = (
            f"**User Mode:** `{res.user_mode}` · **Latency:** `{res.latency_ms:.2f} ms` · "
            f"**Returned:** `{len(res.recommendations)}` items\n\n"
            "| # | Movie Title | Genres | Score |\n|---:|---|---|---:|\n"
        )
        return header + "\n".join(rows)
    except Exception as exc:
        return f"**Error:** `{type(exc).__name__}: {exc}`"


theme = gr.themes.Base(
    primary_hue="teal",
    neutral_hue="slate",
).set(
    body_background_fill="#0B0E14",
    body_text_color="#E2E8F0",
    block_background_fill="#131722",
    block_border_color="#232838",
    block_label_text_color="#94A3B8",
    input_background_fill="#171C29",
    input_border_color="#232838",
    button_primary_background_fill="#5EEAD4",
    button_primary_background_fill_hover="#99F6E4",
    button_primary_text_color="#0B0E14",
)

with gr.Blocks(css=CUSTOM_CSS, theme=theme, title="RecTower · Two-Tower Retrieval") as demo:
    gr.HTML(
        """
        <div class="hero-wrap">
            <div class="hero-eyebrow">RecTower · MovieLens-1M · FAISS + FastAPI</div>
            <div class="hero-title">Two-Tower Retrieval System</div>
            <div class="hero-sub">In-batch InfoNCE with logQ popularity-bias correction, full-catalog ranking (3,533 items), and seen-item filtering.</div>
            <div class="kpi-row">
                <div class="kpi-card"><div class="kpi-val">0.0347</div><div class="kpi-lbl">Full-Catalog NDCG@10 (2.2x)</div></div>
                <div class="kpi-card"><div class="kpi-val">3.3 ms</div><div class="kpi-lbl">FAISS Retrieval p99</div></div>
                <div class="kpi-card"><div class="kpi-val">3,533</div><div class="kpi-lbl">Indexed Movies</div></div>
                <div class="kpi-card"><div class="kpi-val">24/24</div><div class="kpi-lbl">Pytest Suite</div></div>
            </div>
        </div>
        """
    )

    with gr.Tabs():
        with gr.Tab("Live Retrieval"):
            with gr.Row():
                mode = gr.Radio(
                    choices=["Known User (MovieLens-1M)", "Cold-Start User (Demographics)"],
                    value="Known User (MovieLens-1M)",
                    label="User Mode",
                )
                top_k = gr.Slider(minimum=5, maximum=20, value=10, step=1, label="Top-K")
            with gr.Row():
                user_id = gr.Number(value=1, label="User ID (1–6040)", precision=0)
                gender = gr.Dropdown(choices=["M", "F"], value="M", label="Gender (Cold-Start)")
                age = gr.Dropdown(choices=[1, 18, 25, 35, 45, 50, 56], value=25, label="Age Bucket (Cold-Start)")
                occupation = gr.Number(value=7, label="Occupation ID (0–20)", precision=0)
            btn = gr.Button("Retrieve Recommendations", variant="primary")
            out_md = gr.Markdown()
            btn.click(
                fn=run_recommend,
                inputs=[mode, user_id, gender, age, occupation, top_k],
                outputs=out_md,
            )

        with gr.Tab("Project Story Map"):
            gr.HTML(STORY_MAP_HTML)

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
