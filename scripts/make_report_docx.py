"""Build the standalone technical report as a .docx.

Written for a reader who has not followed the work: the choices and the
reasoning for them come before the numbers, every table states what it is
comparable with, and every figure carries a caption that says what to look at.

All numbers here are transcribed from measurements recorded in REVIEW.md,
PAPER_OUTLINE.md and README.md, and from the scorecards under outputs/. This
script does no measuring of its own - it is a renderer, and deliberately so,
because a document generator that recomputes results is a second place for
them to drift.

Usage:
    python scripts/make_report_docx.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from docx import Document                                          # noqa: E402
from docx.enum.section import WD_SECTION                           # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH                      # noqa: E402
from docx.shared import Inches, Pt, RGBColor                       # noqa: E402

OUT = REPO / "Downscaling_Report.docx"
PAPER = REPO / "image_outputs" / "paper"
PROP = REPO / "image_outputs" / "proposal"

GREY = RGBColor(0x55, 0x55, 0x55)
FIGN = {"n": 0}
TABN = {"n": 0}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def style(doc):
    n = doc.styles["Normal"]
    n.font.name = "Calibri"
    n.font.size = Pt(10.5)
    n.paragraph_format.space_after = Pt(6)
    n.paragraph_format.line_spacing = 1.15
    for k, sz in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        s = doc.styles[k]
        s.font.name = "Calibri"
        s.font.size = Pt(sz)
        s.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)
        s.paragraph_format.space_before = Pt(14 if k == "Heading 1" else 10)
        s.paragraph_format.space_after = Pt(4)


def para(doc, text, italic=False, size=None, align=None, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if color:
        r.font.color.rgb = color
    if align:
        p.alignment = align
    return p


def bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(" " + it[1])
        else:
            p.add_run(it)
        p.paragraph_format.space_after = Pt(2)


def figure(doc, path, caption, width=6.1):
    """Embed a figure, or a visible placeholder if the file is absent."""
    p = Path(path)
    FIGN["n"] += 1
    if not p.exists():
        para(doc, f"[Figure {FIGN['n']} missing: {p.name}]", italic=True,
             size=9, color=GREY)
        return
    doc.add_picture(str(p), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {FIGN['n']}. {caption}")
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    c.paragraph_format.space_after = Pt(10)


def table(doc, header, rows, caption=None, widths=None):
    TABN["n"] += 1
    if caption:
        c = doc.add_paragraph()
        r = c.add_run(f"Table {TABN['n']}. {caption}")
        r.font.size = Pt(8.5)
        r.bold = True
        r.font.color.rgb = GREY
        c.paragraph_format.space_after = Pt(2)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(h))
        run.bold = True
        run.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            run.font.size = Pt(9)
            if str(v).startswith("**"):
                run.text = str(v).strip("*")
                run.bold = True
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    return t


def callout(doc, title, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run(title + " ")
    r.bold = True
    r.font.size = Pt(10)
    r2 = p.add_run(text)
    r2.font.size = Pt(10)
    return p


# --------------------------------------------------------------------------- #
# front matter and setup
# --------------------------------------------------------------------------- #
def front(doc):
    para(doc, "Statistical Downscaling of Daily Near-Surface Temperature",
         size=22, align=WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Accuracy and spatial structure are separate objectives",
         size=14, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)
    doc.add_paragraph()
    para(doc, "South-central United States · NASA POWER 0.5°×0.625° → 10 km · "
              "perfect prognosis · Austin spatial holdout",
         size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER, color=GREY)
    doc.add_paragraph()

    doc.add_heading("Abstract", level=1)
    para(doc,
         "Deep statistical downscaling is usually advanced by changing the "
         "architecture, the predictor set, or the target resolution. This "
         "report shows, for daily 2 m temperature over the south-central "
         "United States, that none of these is the binding constraint, and "
         "that two objectives normally reported as one move in opposite "
         "directions.")
    para(doc,
         "Decomposing the residual over a spatial holdout attributes 50.8% of "
         "its variance to a spatially-uniform daily bias between the predictor "
         "and target products, 2.8% to a time-invariant spatial pattern, and "
         "46.4% to a space–time remainder. Acting on that decomposition rather "
         "than on the model cuts holdout RMSE by 30.4% with no retraining, "
         "while ten architectures spanning two orders of magnitude of "
         "parameters tie within seed noise and five static predictor sets move "
         "it by zero.")
    para(doc,
         "Refinement is then tested directly. Training the same model natively "
         "at 25, 10 and 5 km, effective resolution tracks the grid and "
         "sub-30 km amplitude improves, yet accuracy against 45 independent "
         "thermometers becomes significantly worse from 10 km to 5 km (paired "
         "ΔRMSE on refining +0.0196 °C, 95% CI [+0.0100, +0.0289]), while "
         "25 km and 10 km are indistinguishable. Representativeness error — "
         "the point-versus-cell term — falls only 5.2% across a 25-fold "
         "reduction in cell area, so point-level uncertainty cannot be "
         "downscaled away.")
    para(doc,
         "The same decoupling appears across variables and across model "
         "classes. On downward shortwave the identical architecture removes "
         "75% of the interpolation baseline's error against temperature's 33%, "
         "while emitting fine structure at 6.6× truth's amplitude with "
         "coherence that goes negative. A conditional diffusion model beats a "
         "spectrum-matched noise baseline on texture and on the observational "
         "structure function while losing ensemble-mean RMSE. We conclude that "
         "downscaling evaluations must report an amplitude/coherence pair, or "
         "an equivalent structural metric, separately from error, and that the "
         "choice of grid and model should follow from which objective is "
         "wanted.")

    doc.add_heading("How to read this report", level=1)
    bullets(doc, [
        ("Sections 1–3", "set up the problem, the data and the protocol, and "
         "state the design choices with the reason for each."),
        ("Sections 4–6", "are the established baseline: results that motivate "
         "the work but are not its contribution."),
        ("Sections 7–11", "are the contributed results."),
        ("Section 12", "is the synthesis, and the part to read if you read "
         "only one."),
        ("Sections 13–14", "are limitations and reproducibility. The "
         "limitations are specific, not ritual; several of them bound claims "
         "made earlier in the document."),
    ])
    callout(doc, "A note on what is comparable.",
            "RMSE figures in this report are comparable only within a row of a "
            "table and only where the text says so. Scores against different "
            "truth products, on different grids, or on points versus cells are "
            "different quantities. Where a comparison is not available, the "
            "report says so rather than making one.")
    doc.add_page_break()


def sec_problem(doc):
    doc.add_heading("1. The problem, and what makes it hard", level=1)
    para(doc,
         "Statistical downscaling maps a coarse atmospheric field onto a finer "
         "grid. Here the predictor is NASA POWER at 0.5°×0.625° (roughly "
         "50 km) and the target is a 10 km grid in an equal-area projection "
         "(EPSG:5070 Albers), 93×100 cells over the south-central United "
         "States. The setting is perfect prognosis: the model is trained on "
         "same-day fields and never sees a forecast.")
    para(doc,
         "The difficulty is not interpolation. Bicubic interpolation of the "
         "coarse field is already a strong baseline, and the question is what "
         "a learned model adds on top of it. The answer turns out to depend "
         "entirely on which of two things is being asked for:")
    bullets(doc, [
        ("Accuracy.", "How close is the predicted value at a place to the "
         "true value there? Measured by RMSE against gridded truth, and — "
         "more honestly — against point observations."),
        ("Structure.", "Does the field have the right amount of spatial "
         "variability, at the right scales, in the right places? Measured "
         "spectrally, as an amplitude ratio and a coherence against truth at "
         "each wavelength."),
    ])
    para(doc,
         "These are routinely conflated, because a single RMSE is reported and "
         "assumed to stand for both. The central finding of this work is that "
         "they are not only distinct but in tension: the interventions that "
         "improve one frequently degrade the other, and that is a property of "
         "the problem rather than of any particular model.")

    doc.add_heading("1.1 Why the fine scales are the crux", level=2)
    para(doc,
         "Fine-scale structure in daily mean temperature splits into two parts "
         "that behave completely differently:")
    table(doc,
          ["Component", "What drives it", "Model correlation with truth"],
          [["Static, terrain-locked", "Elevation, relief, land cover — fixed "
            "in time", "r = 0.906"],
           ["Day-varying", "Weather on the day — fronts, cloud, soil "
            "moisture", "r ≈ 0.30"]],
          caption="The two halves of fine-scale structure. The split is "
                  "roughly 50/50 by variance for daily mean temperature.")
    figure(doc, PROP / "P4_terrain_3d.png",
           "The two halves of fine-scale structure, draped over the actual "
           "elevation surface. (a) AORC's static pattern follows the Hill "
           "Country escarpment; (b) the model reproduces it; (c) the "
           "day-varying part visibly does not follow terrain at all.",
           width=6.1)
    para(doc,
         "The model already reproduces the terrain-locked half almost "
         "perfectly. The day-varying half has resisted every intervention "
         "tried: a different loss, weather-modulated terrain features, "
         "post-hoc rescaling, more capacity, a finer grid, and a generative "
         "sampler. It sits near r ≈ 0.30 in all of them. Because that half is "
         "close to unpredictable, any mechanism that increases fine-scale "
         "amplitude increases it without increasing the skill to place it — "
         "and against a point measurement, misplaced structure costs more than "
         "no structure. That single sentence explains most of the results "
         "below.")


def sec_data(doc):
    doc.add_heading("2. Data, domain and protocol", level=1)
    table(doc,
          ["Role", "Product", "Native resolution", "Notes"],
          [["Predictor", "NASA POWER", "0.5° × 0.625° (~50 km)",
            "Daily values; bilinear to the target grid"],
           ["Target (primary)", "AORC", "~1 km hourly",
            "Observation-informed analysis; conservatively aggregated"],
           ["Target (comparison)", "ERA5-Land", "0.1° (~9.6–11 km)",
            "Reanalysis; reprojected, not aggregated, at 10 km"],
           ["Target (referee)", "PRISM", "4 km daily",
            "Independent gridded judge; see §2.3 for its caveats"],
           ["Judge", "ISD stations", "point",
            "44–46 thermometers inside the holdout box"],
           ["Terrain", "Copernicus GLO-90", "~90 m",
            "Aggregated to target cells; relief computed natively"],
           ["Land cover", "NLCD 2021", "~208 m",
            "CONUS-only — see §13"]],
          caption="Data sources and their roles.")

    doc.add_heading("2.1 The holdout, and why it is spatial", level=2)
    para(doc,
         "Evaluation uses a spatial holdout: a box around Austin, 1295 land "
         "cells, that no model is trained on. Splits are 2019–21 train, 2022 "
         "validation, 2023 test, so the holdout is out of sample in both space "
         "and time.")
    callout(doc, "Choice:",
            "the holdout is enforced by masking the LOSS, not by rejecting "
            "training patches. Patch rejection would make the holdout depend "
            "on patch size and would leak whenever a patch straddled the "
            "boundary. Loss masking makes the guarantee exact at any patch "
            "size. This choice matters later: a model added during this work "
            "computed its loss over whole patches and therefore trained on the "
            "evaluation cells — see §14.2.")

    doc.add_heading("2.2 Why the target product was changed", level=2)
    para(doc,
         "The project began with ERA5-Land as the target. Swapping it for "
         "AORC, holding architecture, predictors, schedule and scored cells "
         "fixed, produced the largest single effect ever measured here: "
         "ΔRMSE −0.314 °C, Welch t = −61.3. The reason is visible "
         "spectrally — ERA5-Land contains far less fine-scale structure for a "
         "model to learn:")
    table(doc,
          ["Target", "Fine-scale sd over the holdout (°C)"],
          [["AORC", "**0.1240"], ["ERA5-Land", "0.0375"]],
          caption="Fine-scale (sub-60 km) standard deviation of the truth "
                  "field. A model cannot learn structure the target does not "
                  "contain.")
    figure(doc, PAPER / "F9_target_maps.png",
           "The same day in both target products. ERA5-Land is visibly "
           "smoother; the structure the model is asked to learn is present in "
           "one and largely absent from the other.")
    figure(doc, PAPER / "F5_target_swap.png",
           "Changing only the training target, with architecture, predictors, "
           "schedule and scored cells held fixed.")
    para(doc,
         "Against independent thermometers the AORC-trained model is better by "
         "0.099 °C (Welch t = −10.9) at one station and tied at a second, "
         "never worse. The target, not the model, was the binding constraint "
         "on accuracy.")

    doc.add_heading("2.3 Independent referees, and one that misled", level=2)
    para(doc,
         "Single-truth evaluation is insufficient here, and we have a measured "
         "failure case: an intervention that improved agreement with the "
         "training target by 4.5× the between-seed noise was worse than plain "
         "interpolation when scored against an independent product. Any claim "
         "in this report that rests on one truth source is flagged as such.")
    figure(doc, PAPER / "F3_validation.png",
           "Multi-truth validation. An intervention can improve against the "
           "training target and regress against an independent one.")
    callout(doc, "A trap worth recording.",
            "PRISM initially scored 1.9963 °C and looked unusable. It is not "
            "the product that is wrong: PRISM days end at 12 UTC and its "
            "tmean is (tmin+tmax)/2 rather than a mean of the diurnal cycle. "
            "Correcting the clock gives 0.9337; correcting clock and statistic "
            "gives 0.5467. Two other hypotheses were tested and refuted first. "
            "A referee product must be matched on its definitions before it "
            "can referee anything.")


def sec_choices(doc):
    doc.add_heading("3. Design choices, and the reasoning for each", level=1)
    para(doc,
         "This section exists because the choices determine which results are "
         "even possible, and several of them are non-obvious.")
    for title, body in [
        ("Perfect prognosis, not model output statistics",
         "The model sees same-day observed-analysis fields. This isolates the "
         "downscaling question from forecast error, at the cost of not being "
         "directly deployable on forecasts."),
        ("A spatial holdout rather than a random one",
         "Random held-out cells would sit adjacent to training cells and would "
         "be largely interpolable from them. A contiguous box forces genuine "
         "spatial generalisation and is the reason the headline numbers are "
         "higher — and more honest — than a random split would give."),
        ("Equal-area projection",
         "EPSG:5070 Albers, so a cell is a cell anywhere in the domain. In a "
         "lat/lon grid, cell area varies with latitude and an area-weighted "
         "quantity silently changes meaning across the domain."),
        ("Anomalies about a smoothed day-of-year climatology",
         "The model predicts departures from a 15-day-smoothed climatology "
         "fitted on training days only. Without this the network spends most "
         "of its capacity reproducing the seasonal cycle, which is not the "
         "task."),
        ("Five seeds, and a decision rule fixed in advance",
         "A variant counts as an improvement only if its 5-seed mean beats the "
         "baseline by more than the pooled between-seed standard deviation, "
         "floored at 0.01 °C. This was fixed before any run. It is the single "
         "most valuable methodological choice here: several apparent wins — "
         "including an architecture that led a single-seed table — did not "
         "survive it."),
        ("Spectral metrics reported as a pair",
         "Amplitude ratio and coherence are never combined into one score. "
         "The interesting regimes are exactly those where they disagree, and "
         "any single summary number hides them."),
        ("Station observations as the final judge",
         "Gridded truth is itself a model. Where a claim can be tested against "
         "thermometers it is, and where the two disagree the thermometers "
         "win — with the caveat that a point and a cell are different "
         "quantities, quantified in §9.2."),
    ]:
        p = doc.add_paragraph()
        p.add_run(title + ". ").bold = True
        p.add_run(body)


def sec_baseline(doc):
    doc.add_heading("4. Established baseline: what does not work", level=1)
    para(doc,
         "These results motivate everything that follows. They are negative, "
         "and they are reported first because they define the space the "
         "contributed work had to move in.")

    doc.add_heading("4.1 Architecture does not matter", level=2)
    table(doc,
          ["Architecture", "Mean RMSE (°C)", "Seed sd", "Min", "Max"],
          [["Restormer", "**0.7733", "0.0251", "0.7452", "0.8000"],
           ["SwinIR", "0.7757", "0.0103", "0.7650", "0.7890"],
           ["DeepSD", "0.7848", "0.0095", "0.7764", "0.8000"],
           ["ESRT", "0.7900", "0.0191", "0.7727", "0.8118"],
           ["EDSR", "0.7967", "0.0193", "0.7809", "0.8288"],
           ["ConvNeXt", "0.8370", "0.0281", "0.8122", "0.8697"]],
          caption="Six architectures × five seeds, 20 epochs each. Excluding "
                  "ConvNeXt, between-architecture spread is 0.0233 °C against "
                  "a median between-seed sd of 0.0191 °C — a ratio of 1.22×.")
    para(doc,
         "A single-seed table ranked DeepSD first; across five seeds it ranks "
         "third. The tie is real and the identity of the leader was noise. "
         "A 0.21 M-parameter DeepSD is used for most of the work below "
         "because nothing larger earns its cost.")

    doc.add_heading("4.2 Static covariates do not help accuracy", level=2)
    para(doc,
         "Five channel sets were tested at five seeds each against a "
         "pre-registered decision rule. Terrain shape (relief, TPI, slope, "
         "northness/eastness) moved RMSE by less than the noise floor. Land "
         "cover improved SSIM (+0.0084) without improving RMSE, and that gain "
         "replicated across seven other architectures, so it is a property of "
         "the data rather than of one model.")
    para(doc,
         "Nine weather-modulated interaction channels — terrain features "
         "multiplied by same-day weather — were also null on RMSE and "
         "actively harmful to texture placement. Section 7.3 explains why, "
         "with a measured ceiling.")

    doc.add_heading("4.3 But dynamic predictors do", level=2)
    para(doc,
         "Four same-day dynamic fields (wind, humidity, dewpoint, shortwave) "
         "improved RMSE by 7× the between-seed noise, where five static sets "
         "gave zero. This is the decomposition in §5 making a correct "
         "prediction in advance: static inputs compete for a 2.8% slice of "
         "the error, dynamic ones do not.")
    figure(doc, PAPER / "F6_interventions.png",
           "Every intervention tried, against the between-seed noise floor. "
           "The two that clear it act on the large terms of the error budget; "
           "everything aimed at the static term does not.")


def sec_budget(doc):
    doc.add_heading("5. The error budget, and what it licensed", level=1)
    para(doc,
         "The residual over the holdout is decomposed into three orthogonal "
         "terms: a spatially-uniform daily offset μ(t), a time-invariant "
         "spatial pattern s(x), and a space–time remainder ε(x,t). The terms "
         "are constructed so that the fractions sum to one and nothing is "
         "double counted.")
    table(doc,
          ["Term", "What it is", "ERA5-Land target", "AORC target"],
          [["μ(t) uniform daily offset", "One number per day, whole domain",
            "**50.8%", "**54.1%"],
           ["s(x) static pattern", "One map, constant in time", "2.8%", "2.5%"],
           ["ε(x,t) remainder", "Everything else", "46.4%", "43.4%"]],
          caption="Error budget over the holdout, as a share of residual "
                  "variance. Roughly half the error is one number per day.")
    figure(doc, PAPER / "F1_error_budget.png",
           "The error budget. The dominant term is a single number per day — "
           "a bias between two data products, not a modelling failure.")
    para(doc,
         "This reframed the problem. Architecture and static predictors "
         "compete for the 2.8% slice, which is why they were null; the 50.8% "
         "slice is a product-to-product bias that no amount of capacity "
         "addresses.")

    doc.add_heading("5.1 Correcting the offset — the largest gain in the "
                    "project", level=2)
    para(doc,
         "The daily offset is not one number: it is a spatial field. "
         "Estimating it from a 6×6 grid of block means taken over the "
         "training region — using no target values inside the held-out "
         "region — recovers most of it.")
    table(doc,
          ["Quantity", "Value (°C)"],
          [["Oracle: the offset known exactly", "0.5171"],
           ["Model, uncorrected", "0.8307"],
           ["Model, k=6 block-ridge correction", "**0.5465"],
           ["Fraction of the oracle recovered", "**91%"]],
          caption="Offset correction on the holdout. The oracle is the "
                  "irreducible floor if the daily offset were known exactly.")
    figure(doc, PAPER / "F2_offset_estimator.png",
           "The offset estimator. Recovery against the oracle across five "
           "regions and several estimator families; a block-ridge on "
           "training-region means beats an autoregressive estimator that uses "
           "strictly more information.")
    figure(doc, PAPER / "F8_improvement_map.png",
           "Where the offset correction helps, in space. The gain is broad "
           "rather than concentrated, consistent with removing a "
           "domain-scale product bias.")
    callout(doc, "Task boundary.",
            "This correction needs target values over an adjacent region on "
            "the same day. That is a valid setting for spatial extension and "
            "gap-filling; it is not available where no target exists anywhere. "
            "The distinction is stated here because the 30.4% RMSE reduction "
            "is otherwise easy to over-claim.")


def sec_structure(doc):
    doc.add_heading("6. Structure: what the standard metrics do not see",
                    level=1)
    para(doc,
         "None of the metrics above reports whether the output has the right "
         "amount of fine-scale variance. It does not.")
    table(doc,
          ["Wavelength", "Amplitude ratio", "Coherence"],
          [["495 km", "0.958", "0.985"],
           ["165 km", "0.800", "0.568"],
           ["99 km", "**0.629", "0.408"],
           ["55 km", "**0.472", "0.247"],
           ["38 km", "**0.421", "0.108"]],
          caption="Spectral amplitude ratio and coherence for the baseline "
                  "ERA5-Land-trained model. Amplitude ratio is "
                  "sqrt(PSD_model / PSD_truth); 1.0 means correct variance.")
    para(doc,
         "Taking the conventional threshold of sqrt(0.75) — a quarter of the "
         "per-wavenumber energy lost — effective resolution is about 165 km "
         "on a 10 km grid: the field is roughly 16× smoother than the grid it "
         "is written on, while every standard metric looks healthy.")
    callout(doc, "This is not a bug; it is what the loss asks for.",
            "Under a pixel loss, if a scale has correlation ρ < 1 with truth, "
            "the loss-optimal amplitude at that scale is ρ. The model "
            "minimises its loss by shrinking what it cannot predict rather "
            "than predicting it. The measured amplitude ratio tracks the "
            "measured coherence down the whole column, which is exactly that "
            "prediction.")
    figure(doc, PAPER / "F4_fine_scale_skill.png",
           "Fine-scale skill by wavelength. Amplitude and coherence fall "
           "together, which is the signature of a model declining to generate "
           "what it cannot place.")

    doc.add_heading("6.1 Two definitions of 'effective resolution'", level=2)
    callout(doc, "Do not compare these two numbers.",
            "The 165 km figure above uses an AMPLITUDE threshold on the "
            "ERA5-Land-trained model. Section 9 reports effective resolutions "
            "of 57, 22 and 10 km using a COHERENCE threshold (≥ 0.5) on "
            "AORC-trained models. Different definition and different target; "
            "they are not the same quantity and the difference between them "
            "is not a result.")

    doc.add_heading("6.2 A linear control bounds the value of capacity",
                    level=2)
    para(doc,
         "A 2,198-parameter affine model reaches within 4.7× the seed noise "
         "of a 210k-parameter network overall, and exceeds it below 60 km, "
         "where the deep model produces roughly three times the fine-scale "
         "variance at lower coherence. This was the first sign of the "
         "decoupling that organises the rest of this report: the larger model "
         "is not more accurate, and its extra output is structure it cannot "
         "place.")
    figure(doc, PAPER / "F7_capacity.png",
           "Capacity against skill. The affine control is competitive overall "
           "and better where it matters structurally.")


def sec_covariates(doc):
    doc.add_heading("7. Why the covariate question is closed", level=1)
    para(doc,
         "The standing explanation for the covariate nulls was that daily MEAN "
         "temperature averages terrain effects away, and that a diurnal "
         "extreme would behave differently. That explanation is testable and "
         "was tested.")

    doc.add_heading("7.1 Tmin: a harder target where terrain should win",
                    level=2)
    para(doc,
         "Measured from hourly AORC over the holdout, daily minimum "
         "temperature carries 1.7× the fine-scale structure of the daily mean "
         "(0.2452 °C against 0.1446 °C), and its mechanism is cold-air "
         "drainage into valleys — terrain-locked, which is precisely the half "
         "the model already handles well. The terrain channels should have "
         "their best chance here.")
    table(doc,
          ["Quantity", "Tmean", "Tmin"],
          [["Static pattern, model vs truth", "r = 0.906", "r = 0.822"],
           ["Day-varying, model vs truth", "r ≈ 0.30", "r = 0.198"],
           ["Day-varying amplitude ratio", "0.671", "**0.484"]],
          caption="The model is worse on Tmin in exactly the way that "
                  "matters: more fine structure to reproduce, less of it "
                  "captured.")
    para(doc,
         "So Tmin has a larger texture deficit than Tmean, not a smaller one. "
         "It is an argument for the machinery of §8, not for more covariates.")

    doc.add_heading("7.2 The interaction channels", level=2)
    para(doc,
         "Nine weather-modulated interaction channels were built on the "
         "premise that terrain's effect on a given day depends on that day's "
         "weather. They were null on RMSE and harmful to texture placement.")

    doc.add_heading("7.3 The measured ceiling, and why the nulls were "
                    "inevitable", level=2)
    para(doc,
         "Rather than test more channel sets, we measured the ceiling. For "
         "each day separately, a spatial regression of that day's fine-scale "
         "anomaly on the terrain channels was fitted — giving every day its "
         "own coefficients, with no requirement to predict them from weather. "
         "This is far more freedom than any channel set gives a model, so it "
         "is an upper bound.")
    table(doc,
          ["Target", "Terrain → static pattern", "Terrain → day-varying "
           "(per-day ceiling)", "Model's own r²"],
          [["Tmean", "0.438", "**0.021", "≈0.09"],
           ["Tmin", "—", "**0.044", "0.0399"],
           ["Shuffled-cell null", "—", "0.007", "—"]],
          caption="The weather-modulated terrain ceiling. The model is "
                  "already at or above it on both targets.")
    para(doc,
         "The remaining headroom converts to an RMSE prize two orders of "
         "magnitude below the between-seed noise floor. The covariate "
         "question closes on both targets, for the same reason, and not "
         "because the channels are inert — terrain genuinely explains 0.438 "
         "of Tmean's static pattern. It closes because the usable headroom "
         "sits below measurement noise.")
    callout(doc, "How this was nearly misread.",
            "The first verdict rule asked only whether the model was below "
            "the ceiling, and printed 'build the store'. It never asked "
            "whether the gap was measurable, and those two questions differ "
            "by two orders of magnitude here. The rule now converts headroom "
            "to RMSE and compares it to the noise floor before recommending "
            "anything.")


def sec_probabilistic(doc):
    doc.add_heading("8. Probabilistic products: two ways to make an ensemble",
                    level=1)
    para(doc,
         "A deterministic field trained under a pixel loss is over-smooth by "
         "construction (§6). One response is to stop asking for a single "
         "field and produce an ensemble whose members have realistic "
         "structure, with the mean retained as the accuracy product.")

    doc.add_heading("8.1 The cheap incumbent: spectrum-matched noise", level=2)
    para(doc,
         "The residual's own error model is measured — a uniform daily "
         "offset, per-band fine-scale standard deviations, and a coarse "
         "remainder — and noise with that spectrum is injected. A few CPU "
         "hours, no training. It reaches CRPS 0.5276 against a deterministic "
         "MAE of 0.7039, a 25% improvement, and moves the rank histogram's "
         "ends/middle ratio from 25.7 to 2.80.")

    doc.add_heading("8.2 The challenger: conditional residual diffusion",
                    level=2)
    para(doc,
         "An EDM-preconditioned diffusion model (0.559 M parameters, 60 "
         "epochs, 25-member Heun sampling) learns the distribution of the "
         "RESIDUAL — truth minus the offset-corrected deterministic field — "
         "conditioned on the input stack plus that field. Modelling the whole "
         "field would spend most of the capacity re-learning the "
         "terrain-locked half that is already solved, on 1096 training days "
         "that cannot afford it.")
    callout(doc, "Choice:",
            "the comparison is against the cheap incumbent, not against the "
            "deterministic model. Beating a deterministic field on spread is "
            "trivial and uninformative. The question worth asking is whether "
            "GPU training buys anything over a few CPU hours of "
            "spectrum-matched noise.")
    table(doc,
          ["Metric", "Diffusion (1-seed base)", "Diffusion (5-seed base)",
           "Noise injection"],
          [["Member amplitude <60 km", "**0.960", "0.905", "1.346"],
           ["Member coherence <60 km", "**0.555", "0.545", "0.399"],
           ["Member fine-scale sd ratio", "**1.066", "1.030", "1.513"],
           ["Ensemble-mean RMSE (°C)", "0.725", "0.787", "**0.708"],
           ["CRPS at stations (°C)", "**0.514", "0.592", "0.527"],
           ["Rank ends/middle (1.0 ideal)", "**1.614", "2.357", "2.812"],
           ["Station SF 0–30 km (truth 0.144)", "**0.152", "0.153", "0.158"]],
          caption="Diffusion against the spectrum-matched noise ensemble. "
                  "Each property is scored on the object that carries it: "
                  "texture on members, accuracy on the mean, calibration on "
                  "the whole ensemble.")
    figure(doc, PAPER / "F13_diffusion_vs_noise.png",
           "Diffusion against noise injection. (a) amplitude and (b) "
           "coherence by wavelength, with the incumbent's band means as "
           "dashed references; (c) the rank histogram, which shows the "
           "calibration shape rather than only the summary ratio.")
    para(doc,
         "Robust across the conditioning base: texture and the observational "
         "structure function go to diffusion, accuracy goes to noise "
         "injection. Calibration flips with the base and is therefore not "
         "claimed.")

    doc.add_heading("8.3 A negative result worth more than the model", level=2)
    para(doc,
         "Conditioning the diffusion model on a BETTER deterministic field — "
         "the 5-seed mean at RMSE 0.7047 rather than one seed at 0.7143 — "
         "made the ensemble worse on every measure. We had predicted ≈0.716 "
         "for its mean by assuming the excess over base would be preserved; "
         "it was 0.787.")
    para(doc,
         "The assumption was the error. The conditioning field is also the "
         "field subtracted to form the target, so improving it changes what "
         "must be learned, not merely the offset the model starts from. Much "
         "of the additional residual is seed disagreement — epistemic model "
         "noise with no conditional structure to learn — and asking a "
         "conditional generative model to represent it degrades the "
         "conditional mean. A better point estimate is not automatically a "
         "better thing to perturb.")


def sec_resolution(doc):
    doc.add_heading("9. Resolution: does a finer grid help?", level=1)
    para(doc,
         "Earlier work answered this from information content — how much "
         "variance lives below each scale in the truth product. That says "
         "what there is to win. This section asks whether a model can win it, "
         "by training the same architecture natively at three resolutions, "
         "three seeds each.")
    figure(doc, PROP / "P2_information_content.png",
           "How much variance lives below each scale in the truth product. "
           "This bounds what any model could win from refinement; it does "
           "not say whether a model can win it.", width=5.6)
    callout(doc, "Why 5 km is AORC-only.",
            "ERA5-Land at 0.1° is COARSER than a 5 km cell, so training a "
            "5 km model against it would mean fitting an interpolant — the "
            "exact failure §2.2 documents. The ERA5-Land arm therefore "
            "retires at 5 km, and the multi-truth check of §2.3 does not "
            "extend to that row.")

    doc.add_heading("9.1 The result", level=2)
    table(doc,
          ["Grid", "Shape", "Effective resolution", "Amp <30 km",
           "Station RMSE (°C)", "Station CRPS (°C)", "σ_rep (°C)"],
          [["25 km", "38×40", "57 km", "n/a", "**0.8993", "**0.5270",
            "0.3825"],
           ["10 km", "93×100", "22 km", "0.727", "0.9120", "0.5429", "0.3652"],
           ["5 km", "185×200", "10 km", "**0.772", "0.9318", "0.5552",
            "0.3625"]],
          caption="Three native resolutions, scored on the 45 stations all "
                  "three panels share. Effective resolution is the finest "
                  "wavelength still reproduced with coherence ≥ 0.5. "
                  "'Amp <30 km' is undefined at 25 km, whose Nyquist "
                  "wavelength is 50 km.")
    table(doc,
          ["Refinement", "ΔRMSE on refining (°C)", "95% CI", "Verdict"],
          [["25 → 10 km", "+0.0083", "[−0.0097, +0.0271]", "not significant"],
           ["10 → 5 km", "**+0.0196", "**[+0.0100, +0.0289]",
            "**significant"]],
          caption="Paired over stations, bootstrapped over sites. Positive "
                  "means refining made station accuracy WORSE.")
    figure(doc, PAPER / "F10_resolution_tradeoff.png",
           "(a) The paired comparison: refining past 10 km is significantly "
           "harmful. (b) Station RMSE rising while effective resolution "
           "falls. (c) Representativeness error against what cell area alone "
           "would predict.")
    para(doc,
         "The finer models are not failing to resolve structure, which is "
         "what makes this more than a null. Effective resolution tracks the "
         "grid at about 2.2× the cell size, and sub-30 km amplitude improves "
         "from 0.727 to 0.772. The 5 km model produces more fine structure, "
         "places it no better, and scores worse at points.")

    doc.add_heading("9.2 Representativeness error barely depends on "
                    "resolution", level=2)
    para(doc,
         "We had argued, from cell area alone, that a 5 km cell would roughly "
         "halve the point-versus-cell error in RMS: 25 km² against 100 km². "
         "That prediction is refuted.")
    table(doc,
          ["Grid", "Cell area", "σ_rep (°C)"],
          [["25 km", "625 km²", "0.3825"],
           ["10 km", "100 km²", "0.3652"],
           ["5 km", "25 km²", "0.3625"]],
          caption="σ_rep falls 5.2% across a 25-fold reduction in cell area. "
                  "Across stations it spans 0.278–0.990 °C — a range far "
                  "larger than anything resolution does to it.")
    figure(doc, PROP / "P3_calibrated_uncertainty.png",
           "Ensemble calibration against station observations, with the "
           "point-versus-cell term included in the members.", width=5.6)
    para(doc,
         "Representativeness error is dominated by station siting, not by "
         "cell size, and no amount of downscaling fixes where a thermometer "
         "was put. For the question 'how does uncertainty calibrate against "
         "resolution', the answer is flat: point-level uncertainty cannot be "
         "downscaled away.")

    doc.add_heading("9.3 Where the penalty falls — and the mechanism it "
                    "rules out", level=2)
    para(doc,
         "The 10 → 5 km penalty is a domain-wide average. The obvious "
         "hypothesis is terrain: the finer grid resolves more of the Hill "
         "Country escarpment, so misplaced fine structure should cost most "
         "where there is structure to misplace. Tested per station:")
    table(doc,
          ["Quantity", "Value"],
          [["5 km − 10 km station RMSE, mean", "**+0.0196 °C"],
           ["Stations made worse", "**32 / 44"],
           ["Correlation with sub-grid relief", "**r = −0.093"],
           ["Correlation with elevation", "**r = +0.018"]],
          caption="The terrain hypothesis for the refinement penalty.")
    figure(doc, PAPER / "P6_resolution_penalty_terrain.png",
           "(a) Each station on the elevation surface, coloured by how much "
           "refining to 5 km changed its RMSE; red is worse. (b) The same "
           "against sub-grid relief. No spatial clustering and no "
           "correlation.", width=5.4)
    para(doc,
         "The hypothesis is dead. The penalty is spread evenly, uncorrelated "
         "with relief and elevation, and if anything slightly smaller in "
         "rough terrain. 32 of 44 stations are worse, so this is a broad "
         "systematic effect rather than a few badly-sited outliers — which "
         "strengthens the significance result rather than resting it on a "
         "tail. What remains is the mechanism the spectra already point to: "
         "more amplitude everywhere, no better placement anywhere, charged "
         "uniformly by a point measurement.")

    doc.add_heading("9.4 Inherited from the target, or generated by the "
                    "model?", level=2)
    para(doc,
         "Terrain is ruled out. Two candidates remain, and they separate "
         "without touching a model: score the TRUTH PRODUCT itself against "
         "the same thermometers on each grid. If AORC's own station error "
         "grows as the cell shrinks, the model is faithfully reproducing a "
         "target that is drifting away from the point observation, and the "
         "finding is about the product rather than about downscaling.")
    table(doc,
          ["Grid", "Truth vs stations (°C)", "Model vs stations (°C)",
           "Model's excess (°C)"],
          [["25 km", "0.6303", "0.8993", "0.6416"],
           ["10 km", "0.6068", "0.9120", "0.6809"],
           ["5 km", "**0.5905", "**0.9318", "**0.7209"]],
          caption="The target product's own distance from the thermometers, "
                  "beside the model's. 'Excess' is the model's error beyond "
                  "its target's, in quadrature — the part a better model "
                  "could remove.")
    table(doc,
          ["Refinement", "Δ truth vs stations (°C)", "95% CI"],
          [["25 → 10 km", "−0.0266", "[−0.0479, −0.0059]"],
           ["10 → 5 km", "−0.0175", "[−0.0326, −0.0032]"]],
          caption="Paired over stations. Negative means the target moved "
                  "CLOSER to the thermometers as the grid refined.")
    para(doc,
         "The penalty is generated, not inherited. AORC moves significantly "
         "closer to the thermometers as the cell shrinks — as physics "
         "requires, since a smaller cell is a better approximation to a "
         "point — while the model moves away, and the model's excess over "
         "its own target grows monotonically.")
    callout(doc, "Stated at the step that matters:",
            "refining from 10 km to 5 km moves the target 0.0175 °C CLOSER "
            "to the thermometers and the model 0.0196 °C FURTHER away. The "
            "model does not merely fail to exploit the finer target; it "
            "gives back more than the refinement offered.")
    para(doc,
         "This also corroborates §9.2 from an independent estimator. σ_rep "
         "falls 5.2% across the full 25-fold cell-area reduction and the "
         "direct truth-versus-station distance falls 6.3% — the same small "
         "magnitude, measured two different ways. Both refute the prediction "
         "from cell area alone.")

    doc.add_heading("9.5 Filtering the increment does not recover it", level=2)
    para(doc,
         "If the penalty is amplitude the model cannot place, the direct "
         "remedy needs no retraining: low-pass the model's increment over the "
         "interpolation baseline, keeping the scales it can place and "
         "discarding the rest.")
    table(doc,
          ["Grid", "Best cutoff", "Unfiltered", "Filtered", "Change",
           "95% CI", "Fine-scale sd ratio"],
          [["25 km", "60 km", "0.8988", "0.9018", "+0.0026",
            "[−0.0027, +0.0082]", "0.618 → 0.483"],
           ["10 km", "35 km", "0.9102", "0.9044", "−0.0048",
            "[−0.0145, +0.0040]", "0.506 → 0.311"],
           ["5 km", "25 km", "0.9300", "0.9233", "−0.0055",
            "[−0.0135, +0.0023]", "0.529 → 0.350"]],
          caption="Low-passing the increment. Every interval spans zero, and "
                  "the cutoff is chosen post hoc as the minimum over a "
                  "seven-point sweep, so the intervals are optimistic.")
    para(doc,
         "The remedy fails. At 25 km filtering is simply harmful, and it "
         "never closes the gap it was built to close: the best filtered 5 km "
         "model (0.9233) is still worse than the unfiltered 10 km one "
         "(0.9102). Where the gain is nominally positive the trade is bad "
         "anyway — at 10 km, surrendering 39% of the field's fine-scale "
         "spread buys 0.0048 °C that is not significant.")
    para(doc,
         "This is what §6 predicts: under a pixel loss the loss-optimal "
         "amplitude at a scale is its coherence, so the model already shrinks "
         "what it cannot predict and little is left for a filter to remove. "
         "The deterministic model is near its own efficient frontier.")
    callout(doc, "What this rules out, and what stays open.",
            "The penalty is not excess amplitude, because removing amplitude "
            "does not remove it — it is a PLACEMENT problem, and no filter "
            "fixes placement. One candidate was measured and is insufficient "
            "alone: truth's fine-scale sd grows 0.0384 → 0.1240 → 0.1462 "
            "while its total sd stays flat near 8.05, but a quadrature "
            "estimate of that effect accounts for only ~0.002 °C of the "
            "0.0196 °C observed. The mechanism is recorded as OPEN. The next "
            "diagnostic is a scale-resolved decomposition of the station "
            "error.")

    doc.add_heading("9.6 Operational conclusion", level=2)
    figure(doc, PROP / "P1_resolution_decision.png",
           "The resolution decision, summarised: what each step of refinement "
           "buys in structure against what it costs in point accuracy.",
           width=5.6)
    callout(doc, "10 km is the right grid, and not as a compromise.",
            "It is the finest grid at which refinement has not yet begun "
            "costing accuracy, while 25 km already captures everything the "
            "stations can confirm. Going to 5 km buys a real effective "
            "resolution of 10 km at a significant cost in point accuracy and "
            "no reduction in point uncertainty. Anyone who needs the "
            "structure should take that trade knowingly; anyone who needs the "
            "accuracy should not take it at all.")


def sec_solar(doc):
    doc.add_heading("10. A second variable: downward shortwave", level=1)
    para(doc,
         "Every result above is temperature. Solar radiation is the sharpest "
         "available test of transfer, because its spatial pattern is set by "
         "cloud fields rather than by terrain — so the terrain-locked / "
         "day-varying split that organises this entire project should not "
         "carry over. It does not, and the way it fails is more specific than "
         "that.")
    table(doc,
          ["Target", "Terrain → static fine-scale R²",
           "Terrain → day-varying R²"],
          [["Tmean", "**0.438", "0.021"],
           ["Shortwave", "**0.043", "0.027"],
           ["Shuffled-cell null", "—", "0.007"]],
          caption="Terrain's explanatory power for each variable. The "
                  "terrain-locked half — the whole basis of the temperature "
                  "model's texture skill — essentially does not exist for "
                  "shortwave.")
    table(doc,
          ["Variable", "Skill vs interpolation", "30–60 km amp / coh",
           "Below 20 km amp / coh"],
          [["Shortwave", "**0.7486", "0.652 / 0.470", "**2.610 / 0.183"],
           ["Tmean", "0.3274", "0.789 / 0.714", "0.752 / 0.687"]],
          caption="Same architecture, same grid, same recipe, three seeds "
                  "each. 'Skill vs interpolation' is 1 − RMSE_model / "
                  "RMSE_interp, which is comparable across variables; the "
                  "raw RMSEs (25.9 vs 103.0 W/m²; 0.959 vs 1.425 °C) are "
                  "not.")
    figure(doc, PAPER / "F12_solar_vs_temperature.png",
           "Amplitude ratio and coherence by wavelength for both variables. "
           "The temperature model is scale-stable; the shortwave model's "
           "amplitude climbs past 4× while its coherence crosses zero.")
    para(doc,
         "Shortwave removes 75% of the interpolation baseline's error against "
         "temperature's 33%. On RMSE alone it is the better-behaved problem "
         "by a wide margin. Its fine scales are nevertheless noise: per band "
         "it reaches 6.6× truth's amplitude at 15 km with coherence that goes "
         "NEGATIVE at 16 km — not merely useless there but anticorrelated.")
    callout(doc, "A measurement lesson that nearly produced a wrong sentence.",
            "A single mean below 60 km gives 1.55 for shortwave, which reads "
            "as 'somewhat too much texture'. The amplitude ratio is a "
            "PER-BAND ratio, so bands holding almost no power count equally "
            "with those holding it all — which is also how it exceeds 1 while "
            "the variance-weighted sd ratio sits at 0.488. Both numbers are "
            "correct; the band had to be split before the result was visible.")


def sec_baselines(doc):
    doc.add_heading("11. Traditional baselines and extreme events", level=1)
    para(doc,
         "The standard statistical-downscaling baselines are usually compared "
         "on all-days RMSE, where they look reasonable. On the tail that "
         "matters they are worse than doing nothing.")
    table(doc,
          ["Method", "RMSE on the coldest 5% of days (°C)"],
          [["Bicubic interpolation of the coarse field", "**1.0911"],
           ["BCSD (quantile mapping)", "1.1751"],
           ["Lapse-rate baseline", "1.2259"]],
          caption="Cold-tail performance over the holdout. A quantile mapping "
                  "fitted on the whole distribution degrades the tail it was "
                  "partly introduced to fix.")
    para(doc,
         "On the February 2021 cold wave (Winter Storm Uri) the deep model is "
         "2.4× better than raw POWER. Extreme capture is reported separately "
         "from all-days error for the same reason amplitude is reported "
         "separately from coherence: the aggregate hides the regime where the "
         "methods differ most.")


def sec_synthesis(doc):
    doc.add_heading("12. Synthesis: accuracy and structure are separate "
                    "objectives", level=1)
    para(doc,
         "Four independent lines of evidence, using different mechanisms, "
         "produce the same result.")
    table(doc,
          ["Axis", "What was varied", "Finding"],
          [["Capacity", "2,198-parameter affine vs 210k network",
            "Affine has HIGHER coherence at one-third the amplitude"],
           ["Grid", "25 / 10 / 5 km native training",
            "More amplitude, significantly worse station accuracy"],
           ["Variable", "Temperature vs shortwave",
            "2.3× the RMSE skill, fine scales are noise"],
           ["Model class", "Diffusion vs spectrum-matched noise",
            "Wins texture and the structure function, loses the mean"]],
          caption="The decoupling, along four axes.")
    figure(doc, PAPER / "F11_amplitude_coherence_plane.png",
           "The amplitude–coherence plane in two wavelength bands. Every "
           "model measured here on one pair of axes. At 30–60 km the entries "
           "cluster near truth; below 20 km they fly apart. The shaded corner "
           "is high amplitude WITH low coherence — structure produced but not "
           "placed.", width=5.4)
    para(doc,
         "A single mechanism explains all four. The day-varying half of "
         "fine-scale structure sits at r ≈ 0.30 regardless of grid, capacity, "
         "variable or sampler. Anything that raises fine-scale amplitude "
         "therefore raises it without raising placement skill, and a point "
         "measurement charges for the difference.")
    figure(doc, PAPER / "P5_scale_3d.png",
           "(a) The same plane with scale as a third axis: each model traces "
           "a trajectory as wavelength falls, and shortwave's climbs out of "
           "the amplitude = 1 plane from about 25 km. (b) Each grid's reach, "
           "drawn flat because the depth dimension made it harder to read. "
           "Note that the 5 km curve never crosses the coherence floor inside "
           "the measurable band, so its 10 km effective resolution is the "
           "2Δx limit rather than where its skill ends.")

    doc.add_heading("12.1 What this means for practice", level=2)
    bullets(doc, [
        ("Report amplitude and coherence as a pair.", "The informative "
         "regimes are exactly where they disagree. SSIM and KL cannot "
         "substitute: KL has no spatial content at all, and SSIM's window is "
         "a fixed number of CELLS, so it is not comparable across grids."),
        ("Choose the grid from the objective.", "A finer grid is not a free "
         "improvement and past a point is not an improvement at all."),
        ("Decompose the error before searching models.", "The decomposition "
         "predicted, in advance, which interventions could help and by how "
         "much. The two that worked target the large terms; everything aimed "
         "at the 2.8% term failed."),
        ("Do not pool static and dynamic predictors in an ablation.",
         "'Covariates do not help' is true only of the static ones."),
        ("Validate against more than one truth.", "We have a measured case "
         "where a 4.5×-noise improvement against the training target is a "
         "regression against an independent one."),
        ("A better point estimate is not automatically a better thing to "
         "perturb.", "Where a probabilistic product is built on a "
         "deterministic core, improving the core can degrade the ensemble."),
    ])


def sec_loro(doc):
    doc.add_heading("13. Leave-one-region-out: is any of this about Austin?",
                    level=1)
    para(doc,
         "Every trained model above holds out the same Austin box, so every "
         "structural claim is potentially a claim about Austin. The same "
         "architecture was retrained with the holdout moved to three "
         "contrasting regions — the roughest and highest ground, the flattest "
         "and only coastal ground, and moderate plains — two seeds each. No "
         "store rebuild was needed: the holdout is applied from the data "
         "config at train and evaluation time.")
    table(doc,
          ["Region", "Cells", "Static r", "Day-varying r", "Amp<60",
           "Coh<60", "Truth fine sd"],
          [["austin", "1295", "0.911", "**0.236", "0.746", "0.696", "0.1240"],
           ["west", "1443", "0.963", "**0.319", "0.826", "0.673", "0.1338"],
           ["coast", "791", "0.962", "**0.268", "0.973", "0.946", "0.1682"],
           ["north", "1174", "0.873", "**0.314", "0.675", "0.561", "0.1336"]],
          caption="Structural measures by holdout region.")
    table(doc,
          ["Region", "Offset %", "Static %", "Remainder %", "Raw RMSE",
           "Oracle", "Corrected", "Recovery"],
          [["austin", "50.1", "2.7", "47.2", "0.9647", "0.6687", "0.7107",
            "**85.8%"],
           ["west", "44.8", "3.5", "51.6", "1.1000", "0.8166", "0.8857",
            "75.6%"],
           ["coast", "47.9", "6.5", "45.6", "0.8862", "0.6292", "0.7020",
            "71.7%"],
           ["north", "54.9", "2.2", "42.8", "1.0867", "0.7163", "0.8211",
            "71.7%"]],
          caption="Error budget and offset-correction recovery by region. "
                  "RMSE columns are NOT comparable between rows — each region "
                  "is a different set of cells with its own difficulty. The "
                  "ratios are what transfers.")

    doc.add_heading("13.1 What reproduces", level=2)
    bullets(doc, [
        ("The central constraint.", "Day-varying correlation is 0.236–0.319 "
         "across all four regions. The near-unpredictability of the "
         "day-varying half is a property of the problem, not of Austin, and "
         "every null in §7 rests on it."),
        ("Terrain-locked reproduction.", "Static-pattern r is 0.873–0.963 "
         "everywhere, so the model exploits terrain in general rather than "
         "Hill Country terrain in particular."),
        ("The error budget's shape.", "The uniform-offset share is 44.8–54.9% "
         "in all four regions, consistent with a product-to-product bias. The "
         "static share tracks how much fixed structure a box contains — 6.5% "
         "at the coast against 2.2–3.5% inland — exactly as §5 predicts."),
    ])

    doc.add_heading("13.2 What does not transfer cleanly", level=2)
    para(doc,
         "Offset-correction recovery is 85.8% over Austin and 71.7–75.6% "
         "elsewhere. It still works everywhere and remains the largest "
         "practical result in this report, but the headline figure is the "
         "best case rather than the typical one, and should be quoted as a "
         "range.")

    doc.add_heading("13.3 A caution the coast region makes concrete", level=2)
    para(doc,
         "Coast has the best amplitude (0.973) and coherence (0.946) of any "
         "region and day-varying skill no better than anywhere (0.268). Both "
         "are true because its fine-scale variance is dominated by the STATIC "
         "land–sea gradient, which the model reproduces at r = 0.962, so the "
         "spectral measures — which see the total field — look excellent "
         "while the day-varying half is as badly placed as elsewhere.")
    callout(doc, "Coherence alone can look excellent while placement is "
                 "unchanged.",
            "Where a region's fine structure is dominated by a fixed "
            "boundary, spectral agreement is mostly a statement about the "
            "boundary. This reinforces §12 rather than qualifying it, and it "
            "is an argument for reporting the static/day-varying split "
            "alongside amplitude and coherence.")

    doc.add_heading("13.4 A measurement note, because this nearly became a "
                    "false finding", level=2)
    para(doc,
         "The first run reported Austin's day-varying r as 0.47 and appeared "
         "to contradict the ≈0.30 already recorded. It did not — three "
         "different statistics were in play:")
    table(doc,
          ["Statistic", "Austin"],
          [["Per-cell correlation over time, averaged over cells (canonical)",
            "**0.236"],
           ["Pooled over all (day, cell) pairs", "0.47"],
           ["Per-day spatial correlation, averaged over days", "0.42"]],
          caption="Three statistics, three numbers, one question each.")
    para(doc,
         "Pooling includes between-cell variance and inflates the result. "
         "Only the per-cell-over-time measure answers the question the "
         "interaction ceiling asks — can the model track day-to-day variation "
         "at a place — and only it is comparable with the recorded figures. "
         "Seed count was eliminated first (1/2/3 seeds give 0.468/0.472/0.473 "
         "pooled), which left the definition as the suspect.")


def sec_limits(doc):
    doc.add_heading("14. Limitations", level=1)
    para(doc,
         "These are specific, and several of them bound claims made above.")
    bullets(doc, [
        ("The resolution result rests on one station panel in one test year.",
         "44–45 thermometers, 2023, and the paired bootstrap resamples "
         "STATIONS only — it says an ordering holds across sites, not that it "
         "survives a reseed or another year. The 10 → 5 km interval excludes "
         "zero but is 0.02 °C wide. It should be repeated on a second year "
         "before the operating-point recommendation in §9.4 is treated as "
         "settled."),
        ("σ_rep is an upper bound.", "It is inferred from station pairs under "
         "30 km, attributing the whole excess over the gridded pair "
         "difference to representativeness and none to instrument error or to "
         "the gridded product's own fine-scale deficit. The "
         "resolution-independence claim is correspondingly conservative."),
        ("The terrain null is bounded, not proven.", "r = −0.093 with a "
         "bootstrap 95% CI of [−0.431, +0.330] over 44 stations, which "
         "admits a moderate terrain effect. Against elevation it is "
         "tighter, r = +0.018 [−0.203, +0.254]. The claim is 'no detectable "
         "dependence'; ruling out more needs more sites or more years."),
        ("Leave-one-region-out is now run, at 10 km only.", "Three "
         "alternative holdouts, two seeds each (§13). The resolution sweep of "
         "§9 has NOT been repeated off Austin, so the refinement penalty is "
         "still a single-region result."),
        ("All three alternative boxes touch a domain edge.", "Austin is "
         "interior. Unavoidable at this box size in a 93×100 domain, and it "
         "may bias the spectral measures slightly."),
        ("The offset correction's headline is the best case.", "Recovery is "
         "85.8% over Austin against 71.7–75.6% in the other three regions."),
        ("The offset correction needs same-day target values nearby.",
         "Valid for spatial extension and gap-filling; not for downscaling "
         "where no target exists anywhere."),
        ("Land cover is CONUS-only.", "1073 land cells — 13.67% of land, at "
         "26.96–29.80 N and 104.04–99.46 W in northern Mexico — carry "
         "nearest-neighbour-imputed land cover. Crucially, 0 of the 1295 "
         "held-out cells are affected, so no reported number is; the cost is "
         "confined to training inputs."),
        ("Solar is one year, three seeds, one truth product.",
         "The terrain-ceiling contrast (0.438 vs 0.043) is the robust part; "
         "the amplitude and coherence numbers are single-product."),
        ("Diffusion is one architecture at one capacity.", "0.559 M "
         "parameters, 60 epochs, 1096 training days. We do not claim it is "
         "the best achievable generative result, only that it beats a "
         "specific cheap baseline on specific properties."),
        ("Tmax is untested.", "Tmin is done; the diurnal-extreme argument is "
         "closed on one of the two extremes."),
    ])


def sec_repro(doc):
    doc.add_heading("15. Reproducibility, and defects worth recording",
                    level=1)
    doc.add_heading("15.1 Where things live", level=2)
    table(doc,
          ["Artefact", "Location"],
          [["Resolution sweep", "scripts/resolution_skill.py → "
            "outputs/resolution/"],
           ["Target vs stations per grid", "scripts/truth_at_stations.py → "
            "outputs/resolution/truth_at_stations.json"],
           ["Low-pass sweep", "scripts/lowpass_increment.py → "
            "outputs/resolution/lowpass_increment.json"],
           ["Leave-one-region-out", "configs/data_sc_aorc_{west,coast,north}"
            ".yaml, slurm/vista_loro.sh, scripts/loro_report.py → "
            "outputs/loro/"],
           ["Second variable", "scripts/solar_skill.py, "
            "scripts/terrain_ceiling.py → outputs/solar/"],
           ["Diffusion", "models/diffusion.py, scripts/train_diffusion.py, "
            "scripts/score_diffusion.py → outputs/diffusion/"],
           ["Probabilistic product", "scripts/make_probabilistic_product.py "
            "→ outputs/product/"],
           ["Figures F1–F9", "scripts/make_paper_figures.py"],
           ["Figures F10–F13", "scripts/make_results_figures.py"],
           ["3D figures P4–P6", "scripts/make_terrain_3d.py, "
            "scripts/make_scale_3d.py, "
            "scripts/make_resolution_terrain_3d.py"],
           ["Rotating animation", "scripts/make_scale_rotation.py"],
           ["This document", "scripts/make_report_docx.py"]],
          caption="Code map for the results in this report.")

    doc.add_heading("15.2 Defects that would have corrupted a result", level=2)
    para(doc,
         "These are recorded because each was SILENT — none crashed, and "
         "several produced plausible numbers. They are the strongest "
         "practical argument in this report for checking a measurement "
         "against something it cannot fake.")
    bullets(doc, [
        ("The diffusion loss was unmasked.", "It was taken over whole "
         "patches, so the model trained on the 1295 held-out cells it was "
         "scored on, and on off-land targets whose 99th percentile is "
         "10.4 °C against a land sd of 0.93. Its sigma_data was measured on "
         "the wrong cells and was 2.2× mis-scaled. Found by chasing a "
         "+0.42 °C bias that was too large for sampling noise — and removing "
         "the leak made the model BETTER, because the off-land contamination "
         "was the dominant damage."),
        ("A duplicate dictionary key.", "POWER_CHANNELS listed "
         "ALLSKY_SFC_SW_DWN twice. Python keeps the last value silently, so a "
         "documented aliasing was dead code and the solar build failed after "
         "running to completion."),
        ("A dead input channel.", "coastal_dist was identically zero on any "
         "fresh environment: geopandas and shapely were declared but not "
         "installed, and nothing in the repository ever fetched the coastline "
         "vector the derivation reads. The guard that caught it only fires at "
         "the END of a build."),
        ("A hardcoded developer path.", "Two scripts inserted an absolute "
         "laptop path into sys.path. One of them ran as the last step of a "
         "cluster job under `|| true`, so the job printed its section header, "
         "swallowed the traceback and exited 0. A result that silently does "
         "not exist is worse than one that is wrong, because nothing "
         "contradicts it."),
        ("Station panels that were not the same stations.", "The holdout box "
         "is snapped to grid indices independently per resolution, giving "
         "45/46/46 stations. Scoring each grid on its own panel would have "
         "compared different station sets and reported the difference as a "
         "resolution effect."),
        ("A sub-Nyquist effective resolution.", "A radial bin of a 2D "
         "spectrum extends to |k| = √2·k_Nyquist, so the 10 km grid initially "
         "reported an effective resolution of 15 km — below its own Nyquist "
         "wavelength, and therefore impossible."),
    ])
    callout(doc, "The pattern.",
            "Every one of these produced a plausible number rather than an "
            "error. The checks that caught them were, in every case, a "
            "comparison against something structurally independent: a "
            "physical bound, an observation the model never saw, a prediction "
            "made in advance, or a sign convention that had to agree in two "
            "places.")


def main():
    doc = Document()
    style(doc)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(0.9)
    front(doc)
    sec_problem(doc)
    sec_data(doc)
    sec_choices(doc)
    sec_baseline(doc)
    sec_budget(doc)
    sec_structure(doc)
    sec_covariates(doc)
    sec_probabilistic(doc)
    sec_resolution(doc)
    sec_solar(doc)
    sec_baselines(doc)
    sec_synthesis(doc)
    sec_loro(doc)
    sec_limits(doc)
    sec_repro(doc)
    doc.save(OUT)
    print(f"wrote {OUT}")
    print(f"  {FIGN['n']} figures, {TABN['n']} tables")


if __name__ == "__main__":
    main()
