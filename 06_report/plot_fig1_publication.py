"""Vẽ Hình 1: Sơ đồ quy trình tối giản (Bước 3 & 4 song song) cho DS111."""

from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "06_report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Bảng màu tối giản đồng bộ
INK = "#0F172A"
BODY = "#334155"
BORDER = "#CBD5E1"
CARD_BG = "#F8FAFC"
NAVY = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#B45309"
INDIGO = "#1E3A8A"


def apply_style():
    """Thiết lập font tiếng Việt sạch và xuất vector sắc nét."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Segoe UI", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def draw_step(ax, x, y, w, h, color, step_lbl, title, body):
    """Vẽ một thẻ bước phẳng tối giản không kèm ô mẫu ở đáy."""
    card = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.10",
        facecolor=CARD_BG,
        edgecolor=BORDER,
        linewidth=1.1,
        zorder=2,
    )
    ax.add_patch(card)

    bar = FancyBboxPatch(
        (x + 0.015, y + h - 0.085),
        w - 0.03,
        0.075,
        boxstyle="round,pad=0.0,rounding_size=0.035",
        facecolor=color,
        edgecolor="none",
        zorder=3,
    )
    ax.add_patch(bar)

    ax.text(
        x + w / 2, y + h - 0.24, step_lbl,
        ha="center", va="top", fontsize=7.6, fontweight="bold",
        color=color, zorder=4,
    )
    ax.text(
        x + w / 2, y + h - 0.48, title,
        ha="center", va="top", fontsize=9.8, fontweight="bold",
        color=INK, zorder=4,
    )
    ax.text(
        x + w / 2, y + (h - 0.72) / 2, body,
        ha="center", va="center", fontsize=7.85, color=BODY,
        linespacing=1.42, zorder=4,
    )


def draw_elbow(ax, pts, color, lw=1.55):
    """Vẽ đường nối vuông góc mảnh và đầu mũi tên sắc nét."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ax.plot(
        xs[:-1],
        ys[:-1],
        color=color,
        linewidth=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=3,
    )
    arr = FancyArrowPatch(
        pts[-2],
        pts[-1],
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color,
        linewidth=lw,
        zorder=4,
    )
    ax.add_patch(arr)


def main():
    """Tạo và xuất Hình 1 tối giản (PNG 350 dpi, PDF, SVG)."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10.8, 3.85))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    ax.text(
        5.4, 3.50,
        "QUY TRÌNH PHÂN TÍCH & DỰ ĐOÁN GIÁ NHÀ Ở TP.HCM",
        ha="center", va="center", fontsize=12.8, fontweight="bold", color=INK,
    )

    # Tọa độ cân đối giữa 4 cột (Bước 3 & 4 xếp song song)
    w_side, h_side = 2.02, 1.72
    y_side = 0.88
    w_mid, h_mid = 2.48, 1.38
    y_top, y_bot = 1.78, 0.24
    mid_y = y_side + h_side / 2

    x1 = 0.26
    x2 = 2.68
    x3 = 5.34
    x5 = 8.46

    draw_step(
        ax, x1, y_side, w_side, h_side, NAVY,
        "BƯỚC 1", "Thu thập dữ liệu",
        "Batdongsan.com.vn\nScrapling · Parquet\nChống trùng URL",
    )
    draw_step(
        ax, x2, y_side, w_side, h_side, NAVY,
        "BƯỚC 2", "Tiền xử lý",
        "Lọc lỗi, trùng & thỏa thuận\nChuẩn hóa 24 quận/huyện\nOriginal < Regex < LLM",
    )
    draw_step(
        ax, x3, y_top, w_mid, h_mid, TEAL,
        "BƯỚC 3", "EDA & Kiểm định",
        "Thống kê mô tả (IQR)\nPearson & Spearman\nWelch ANOVA · Kruskal · η²",
    )
    draw_step(
        ax, x3, y_bot, w_mid, h_mid, AMBER,
        "BƯỚC 4", "Mô hình & SHAP",
        "IterativeImputer (Train)\n5 họ mô hình · FS1–FS4\nLGBM_Tweedie · SHAP",
    )
    draw_step(
        ax, x5, y_side, w_side, h_side, INDIGO,
        "BƯỚC 5", "Dashboard",
        "Streamlit · 3 Tab\nĐịnh vị & Gợi ý (1.839)\nThẩm định giá (1.818)",
    )

    # Căn chỉnh đầu nối vuông góc
    c_top = y_top + h_mid / 2
    c_bot = y_bot + h_mid / 2
    split_x = x2 + w_side + 0.30
    merge_x = x3 + w_mid + 0.32

    draw_elbow(ax, [(x1 + w_side + 0.03, mid_y), (x2 - 0.03, mid_y)], NAVY)

    ax.plot(
        [x2 + w_side + 0.03, split_x], [mid_y, mid_y],
        color=NAVY, lw=1.55, zorder=3,
    )
    ax.scatter([split_x], [mid_y], s=14, color=NAVY, zorder=5)
    draw_elbow(
        ax, [(split_x, mid_y), (split_x, c_top), (x3 - 0.03, c_top)], TEAL
    )
    draw_elbow(
        ax, [(split_x, mid_y), (split_x, c_bot), (x3 - 0.03, c_bot)], AMBER
    )

    ax.plot(
        [x3 + w_mid + 0.03, merge_x], [c_top, c_top],
        color=TEAL, lw=1.55, zorder=3,
    )
    ax.plot(
        [x3 + w_mid + 0.03, merge_x], [c_bot, c_bot],
        color=AMBER, lw=1.55, zorder=3,
    )
    ax.plot(
        [merge_x, merge_x], [c_bot, c_top],
        color=INDIGO, lw=1.55, zorder=3,
    )
    ax.scatter([merge_x], [mid_y], s=14, color=INDIGO, zorder=5)
    draw_elbow(ax, [(merge_x, mid_y), (x5 - 0.03, mid_y)], INDIGO)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for ext, dpi in [("png", 350), ("pdf", None), ("svg", None)]:
        out = OUT_DIR / f"fig1_pipeline_workflow.{ext}"
        kwargs = {"bbox_inches": "tight", "pad_inches": 0.14}
        if dpi is not None:
            kwargs["dpi"] = dpi
        plt.savefig(out, **kwargs)
        print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
