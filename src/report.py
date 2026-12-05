"""
Generate the Model Comparison Report (deliverable) from the saved metrics.

Usage (from the project root, after training + evaluation):
    python -m src.report

Reads  reports/metrics/*.csv|json  and  reports/figures/*.png
Writes reports/Model_Comparison_Report.docx  (Word, with tables & figures)
       reports/Model_Comparison_Report.md    (same content for GitHub)

All numbers and the conclusions are computed from the metric files, so the
report always matches the latest training run.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src import config

DOCX_PATH = config.REPORTS_DIR / "Model_Comparison_Report.docx"
MD_PATH = config.REPORTS_DIR / "Model_Comparison_Report.md"

PRETTY = {
    "custom_cnn": "Custom CNN",
    "tl_mobilenetv2": "Transfer Learning (MobileNetV2)",
    "tl_efficientnetb0": "Transfer Learning (EfficientNetB0)",
    "tl_resnet50": "Transfer Learning (ResNet50)",
}


def _pretty(key: str) -> str:
    return PRETTY.get(key, key)


def _read_csv(name: str) -> Optional[pd.DataFrame]:
    p = config.METRICS_DIR / name
    return pd.read_csv(p) if p.exists() else None


def _read_json(name: str) -> Optional[dict]:
    p = config.METRICS_DIR / name
    return json.loads(p.read_text()) if p.exists() else None


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


# --------------------------------------------------------------------------
# Content assembly (shared by the .md and .docx writers)
# --------------------------------------------------------------------------
class Report:
    """Collects sections as simple blocks: heading, paragraph, bullets, table, image."""

    def __init__(self):
        self.blocks: List[tuple] = []

    def h(self, text, level=1):
        self.blocks.append(("h", text, level))

    def p(self, text):
        self.blocks.append(("p", text))

    def bullets(self, items):
        self.blocks.append(("ul", list(items)))

    def table(self, df: pd.DataFrame):
        self.blocks.append(("table", df))

    def image(self, path: Path, caption: str, width_in: float = 6.0):
        if path.exists():
            self.blocks.append(("img", path, caption, width_in))


def classification_conclusions(cmp: pd.DataFrame) -> List[str]:
    """Plain-English findings computed from the comparison table."""
    out = []
    best = cmp[cmp["selected"]].iloc[0] if cmp["selected"].any() else cmp.iloc[0]
    others = cmp[cmp["model"] != best["model"]]
    out.append(f"**{_pretty(best['model'])}** was selected for deployment "
               f"(highest validation F1). On the unseen test set it reached "
               f"{_pct(best['test_accuracy'])} accuracy and an F1-score of "
               f"{best['test_f1']:.4f}.")
    for _, o in others.iterrows():
        d_acc = best["test_accuracy"] - o["test_accuracy"]
        d_f1 = best["test_f1"] - o["test_f1"]
        out.append(f"Versus {_pretty(o['model'])}: {d_acc * 100:+.2f} percentage points "
                   f"test accuracy and {d_f1:+.4f} test F1.")
        if "training_time_min" in cmp and pd.notna(o.get("training_time_min")):
            ratio = o["training_time_min"] / max(best["training_time_min"], 1e-9)
            faster = "faster" if ratio > 1 else "slower"
            out.append(f"Training time: {best['training_time_min']:.1f} min vs "
                       f"{o['training_time_min']:.1f} min, so the selected model trained "
                       f"{max(ratio, 1 / ratio):.1f}x {faster}.")
    if "val_test_gap" in cmp:
        g = cmp.set_index("model")["val_test_gap"].abs()
        out.append(f"Generalization: the smallest validation-to-test accuracy gap was "
                   f"{_pretty(g.idxmin())} ({g.min() * 100:.2f} pp). Gaps below about "
                   f"2 pp indicate the model generalizes to unseen images.")
    if "train_val_gap" in cmp:
        for _, r in cmp.iterrows():
            gap = r["train_val_gap"]
            if pd.notna(gap) and gap > 0.05:
                out.append(f"{_pretty(r['model'])} shows signs of over-fitting "
                           f"(training accuracy {gap * 100:.1f} pp above validation).")
    for _, r in cmp.iterrows():
        rep = _read_json(f"{r['model']}_classification_report.json")
        if rep:
            weaker = min(config.CLASS_NAMES, key=lambda c: rep[c]["recall"])
            out.append(f"{_pretty(r['model'])}: the lower recall is on "
                       f"'{weaker}' ({rep[weaker]['recall']:.3f}), so most of its errors "
                       f"are {weaker}s predicted as the other class.")
    return out


def build_report() -> Report:
    r = Report()
    r.h("Aerial Object Classification & Detection — Model Comparison Report", 0)
    r.p(f"Generated {date.today():%d %B %Y} from the saved metric files in "
        "reports/metrics. Domain: aerial surveillance, wildlife monitoring, "
        "and security & defence.")

    # 1. Problem & data ----------------------------------------------------
    r.h("1. Problem statement")
    r.p("Classify aerial images as Bird or Drone with a custom CNN and a "
        "transfer-learning model, compare the two, deploy the better one in "
        "Streamlit, and use YOLOv8 to detect and localise birds and drones in "
        "full scenes.")

    r.h("2. Datasets")
    cls_sum = _read_csv("cls_dataset_summary.csv")
    if cls_sum is not None:
        pivot = cls_sum.pivot(index="split", columns="class", values="count") \
            .reindex(config.SPLITS)
        pivot["total"] = pivot.sum(axis=1)
        r.p("Classification dataset (RGB .jpg, resized to 224×224 and "
            "normalised to [0, 1]):")
        r.table(pivot.reset_index())
        n_bad = int(cls_sum["corrupted"].sum())
        tr = pivot.loc["train", config.CLASS_NAMES]
        ratio = tr.max() / max(tr.min(), 1)
        balance = (f"imbalanced ({ratio:.2f}:1, {tr.idxmax()} : {tr.idxmin()}), so "
                   "balanced class weights were applied during training"
                   if ratio >= config.IMBALANCE_THRESHOLD else "balanced")
        r.p(f"Corrupted images found: {n_bad}. The training split is {balance}.")
    det_sum = _read_csv("det_dataset_summary.csv")
    if det_sum is not None:
        r.p("Object detection dataset (YOLOv8 format, class 0 = bird, 1 = drone):")
        r.table(det_sum[["split", "images", "background_images",
                         "bird_boxes", "drone_boxes"]])
    r.image(config.FIGURES_DIR / "cls_class_distribution.png",
            "Figure 1 – Classification images per split and class", 5.0)
    r.image(config.FIGURES_DIR / "cls_augmentation_preview.png",
            "Figure 2 – Training augmentation: crop, flips, rotation, zoom, brightness")

    # 3. Models -------------------------------------------------------------
    r.h("3. Models and training setup")
    r.bullets([
        "Custom CNN: 4 blocks of [Conv2D → BatchNorm → ReLU] ×2 → MaxPooling → "
        "Dropout (32-64-128-256 filters), GlobalAveragePooling → Dense 256 → "
        "Dropout 0.5 → sigmoid output.",
        "Transfer learning: ImageNet backbone with a new head (GAP → Dropout → "
        "Dense 128 → Dropout → sigmoid). Phase 1 trains the head on the frozen "
        "backbone (Adam 1e-3). Phase 2 fine-tunes the top 30 backbone layers "
        "(Adam 1e-5, BatchNorm kept frozen).",
        "Shared: binary cross-entropy, EarlyStopping (val_loss, patience 6, "
        "restores the best weights), ModelCheckpoint, ReduceLROnPlateau. "
        "Accuracy, Precision, Recall and F1 were tracked every epoch.",
        "YOLOv8: a COCO-pretrained checkpoint fine-tuned at 640 px with early "
        "stopping, then evaluated with mAP@50 and mAP@50-95.",
    ])

    # 4. Classification results ---------------------------------------------
    cmp = _read_csv("model_comparison.csv")
    r.h("4. Classification results (test set)")
    if cmp is None:
        r.p("model_comparison.csv not found. Run `python -m src.evaluate` first.")
    else:
        cmp["selected"] = cmp["selected"].astype(str).str.lower() == "true"
        table = pd.DataFrame({
            "Model": cmp["model"].map(_pretty),
            "Accuracy": cmp["test_accuracy"].map(_pct),
            "Precision": cmp["test_precision"].round(4),
            "Recall": cmp["test_recall"].round(4),
            "F1-score": cmp["test_f1"].round(4),
            "Train time (min)": cmp.get("training_time_min", pd.Series(dtype=float)).round(1),
            "Epochs": cmp.get("epochs_run"),
            "Params (M)": cmp.get("total_params_M", pd.Series(dtype=float)).round(2),
            "Val→Test gap": (cmp["val_test_gap"] * 100).round(2).astype(str) + " pp",
            "Selected": cmp["selected"].map({True: "✔", False: ""}),
        })
        r.table(table)
        r.p("Precision, recall and F1 treat drone as the positive class. "
            "The generalization gap is validation accuracy minus test accuracy.")
        r.image(config.FIGURES_DIR / "model_comparison.png",
                "Figure 3 – Test-set metrics per model")

        r.h("4.1 Training curves", 2)
        for i, key in enumerate(cmp["model"]):
            r.image(config.FIGURES_DIR / f"{key}_curves.png",
                    f"Figure 4.{i + 1} – {_pretty(key)}: accuracy and loss")

        r.h("4.2 Confusion matrices and classification reports", 2)
        for i, key in enumerate(cmp["model"]):
            r.image(config.FIGURES_DIR / f"{key}_confusion_matrix.png",
                    f"Figure 5.{i + 1} – {_pretty(key)} confusion matrix", 3.6)
            rep = _read_json(f"{key}_classification_report.json")
            if rep:
                rows = [{"Class": c, "Precision": round(rep[c]["precision"], 4),
                         "Recall": round(rep[c]["recall"], 4),
                         "F1-score": round(rep[c]["f1-score"], 4),
                         "Support": int(rep[c]["support"])}
                        for c in config.CLASS_NAMES + ["macro avg", "weighted avg"]]
                r.p(f"{_pretty(key)} — classification report:")
                r.table(pd.DataFrame(rows))

        r.h("4.3 Findings", 2)
        r.bullets(classification_conclusions(cmp))

    # 5. Detection ------------------------------------------------------------
    r.h("5. Object detection results (YOLOv8)")
    yolo = _read_csv("yolo_metrics.csv")
    if yolo is None:
        r.p("yolo_metrics.csv not found. Run `python -m src.yolo_detection --step all`.")
    else:
        y = yolo.copy()
        y["split"] = y["split"].replace({"val": "validation"})
        r.table(y.rename(columns={"mAP50": "mAP@50", "mAP50_95": "mAP@50-95"}))
        t = yolo[(yolo["split"] == "test")].set_index("class")
        if "all" in t.index:
            pts = [f"On the test split YOLOv8 reached mAP@50 = {t.loc['all', 'mAP50']:.3f} "
                   f"and mAP@50-95 = {t.loc['all', 'mAP50_95']:.3f} (precision "
                   f"{t.loc['all', 'precision']:.3f}, recall {t.loc['all', 'recall']:.3f})."]
            per = t.drop(index="all", errors="ignore")
            if len(per) == 2:
                hi, lo = per["mAP50"].idxmax(), per["mAP50"].idxmin()
                pts.append(f"'{hi}' is detected more reliably than '{lo}' "
                           f"(mAP@50 {per.loc[hi, 'mAP50']:.3f} vs {per.loc[lo, 'mAP50']:.3f}). "
                           "Small, distant objects and cluttered sky backgrounds "
                           "account for most misses.")
            r.bullets(pts)
        r.image(config.FIGURES_DIR / "yolo_results.png",
                "Figure 6 – YOLOv8 training curves (loss, precision, recall, mAP)")
        r.image(config.FIGURES_DIR / "yolo_confusion_matrix_normalized.png",
                "Figure 7 – YOLOv8 normalised confusion matrix", 4.5)
        r.image(config.FIGURES_DIR / "yolo_test_predictions.png",
                "Figure 8 – YOLOv8 predictions on test images")

    # 6. Conclusion ------------------------------------------------------------
    r.h("6. Conclusion and deployment")
    best_path = config.CLS_MODELS_DIR / "best_model.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if best:
        r.p(f"The {_pretty(best['source_model'])} classifier was exported as "
            f"models/classification/best_model.keras (test accuracy "
            f"{_pct(best['test_accuracy'])}, test F1 {best['test_f1']:.4f}). The "
            "YOLOv8 weights were exported as models/yolov8/best.pt. The Streamlit "
            "app (streamlit run app.py) serves both: a Bird/Drone label with a "
            "confidence score, and detection results with bounding boxes.")
    r.p("Possible improvements: train YOLOv8s or YOLOv8m at a larger image "
        "size for small birds, add hard-negative examples (kites, planes), "
        "and use test-time augmentation for the classifier.")
    return r


# --------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------
def write_markdown(r: Report, path: Path = MD_PATH) -> Path:
    lines = []
    for b in r.blocks:
        kind = b[0]
        if kind == "h":
            lines += [f"{'#' * (b[2] + 1)} {b[1]}", ""]
        elif kind == "p":
            lines += [b[1], ""]
        elif kind == "ul":
            lines += [f"- {x}" for x in b[1]] + [""]
        elif kind == "table":
            lines += [b[1].to_markdown(index=False), ""]
        elif kind == "img":
            rel = Path(b[1]).relative_to(config.REPORTS_DIR).as_posix()
            lines += [f"![{b[2]}]({rel})", f"*{b[2]}*", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_docx(r: Report, path: Path = DOCX_PATH) -> Path:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    def add_rich(par, text):
        """Render **bold** spans."""
        parts = text.split("**")
        for i, part in enumerate(parts):
            run = par.add_run(part)
            run.bold = i % 2 == 1

    for b in r.blocks:
        kind = b[0]
        if kind == "h":
            doc.add_heading(b[1], level=b[2])
        elif kind == "p":
            add_rich(doc.add_paragraph(), b[1])
        elif kind == "ul":
            for item in b[1]:
                add_rich(doc.add_paragraph(style="List Bullet"), item)
        elif kind == "table":
            df = b[1]
            t = doc.add_table(rows=1, cols=len(df.columns))
            t.style = "Light Grid Accent 1"
            for j, c in enumerate(df.columns):
                t.rows[0].cells[j].text = str(c)
            for _, row in df.iterrows():
                cells = t.add_row().cells
                for j, v in enumerate(row):
                    cells[j].text = "" if pd.isna(v) else str(v)
            for row in t.rows:
                for cell in row.cells:
                    for par in cell.paragraphs:
                        for run in par.runs:
                            run.font.size = Pt(9)
            doc.add_paragraph()
        elif kind == "img":
            doc.add_picture(str(b[1]), width=Inches(b[3]))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph(b[2])
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].italic = True
            cap.runs[0].font.size = Pt(9)
    doc.save(path)
    return path


def main():
    config.ensure_dirs()
    report = build_report()
    print("Wrote", write_markdown(report))
    print("Wrote", write_docx(report))


if __name__ == "__main__":
    main()
