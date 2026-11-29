"""Build slides/OU_AI_Search_and_Games.pptx from the repo's saved outputs.

Run from the repo root:  python tools/build_deck.py
Requires: python-pptx, Pillow.
"""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A_FIG = ROOT / "projects/1_A-star/outputs/figures"
G_FIG = ROOT / "projects/2_Games_Minimax_MCTS/outputs/figures"
ASSETS = ROOT / "assets"

GOLD = RGBColor(0xB5, 0x9A, 0x57)
INK = RGBColor(0x14, 0x14, 0x14)
GRAY = RGBColor(0x5F, 0x5F, 0x5F)
CREAM = RGBColor(0xF3, 0xEB, 0xD5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
state = {"n": 0}


def box(slide, x, y, w, h, fill=None, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def text(slide, x, y, w, h, s, size=18, bold=False, color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = s
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = font
    return tb


def bullets(slide, x, y, w, h, items, size=18, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = it.startswith("  ")
        p.level = 1 if sub else 0
        p.space_after = Pt(6)
        r = p.add_run(); r.text = ("– " if sub else "• ") + it.strip()
        r.font.size = Pt(size - 2 if sub else size); r.font.color.rgb = color; r.font.name = FONT
    return tb


def picture(slide, path, x, y, w, h):
    """Place an image inside the (x, y, w, h) box, preserving aspect ratio, centred."""
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def table(slide, x, y, w, rows, col_w=None, size=14, row_h=0.4, bold_last=False):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shp.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        tbl.rows[r].height = Inches(row_h)
        for c, val in enumerate(row):
            cell = tbl.cell(r, c); cell.text = str(val)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            f = p.runs[0].font; f.size = Pt(size); f.name = FONT
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = INK; f.color.rgb = WHITE; f.bold = True
            else:
                cell.fill.fore_color.rgb = CREAM if r % 2 == 0 else WHITE
                f.color.rgb = INK
                f.bold = bold_last and r == len(rows) - 1
    return tbl


def new_slide(title, subtitle=None, notes=None):
    s = prs.slides.add_slide(BLANK)
    state["n"] += 1
    box(s, 0, 0, 13.333, 0.12, fill=GOLD)
    box(s, 0.5, 0.45, 0.09, 0.8, fill=GOLD)
    text(s, 0.7, 0.4, 11.4, 0.7, title, size=32, bold=True)
    if subtitle:
        text(s, 0.7, 1.0, 11.4, 0.4, subtitle, size=16, color=GRAY)
    # footer
    box(s, 0, 7.18, 13.333, 0.32, fill=INK)
    text(s, 0.5, 7.2, 9, 0.28, "Manidip Debnath  |  Oakland University  |  Search & Games AI", size=11, color=WHITE)
    text(s, 12.2, 7.2, 0.7, 0.28, str(state["n"]), size=11, color=WHITE, align=PP_ALIGN.RIGHT)
    picture(s, ASSETS / "logos/ou_grizzly.png", 12.45, 0.25, 0.65, 0.65)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def code_box(slide, x, y, w, h, code, size=13):
    box(slide, x, y, w, h, fill=RGBColor(0xF6, 0xF6, 0xF6), line=RGBColor(0xCC, 0xCC, 0xCC))
    tb = slide.shapes.add_textbox(Inches(x + 0.1), Inches(y + 0.08), Inches(w - 0.2), Inches(h - 0.16))
    tf = tb.text_frame; tf.word_wrap = True
    for i, line in enumerate(code.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = line
        r.font.size = Pt(size); r.font.name = "Consolas"; r.font.color.rgb = INK


# ---------------------------------------------------------------- 1 title
s = prs.slides.add_slide(BLANK); state["n"] += 1
box(s, 0, 0, 13.333, 0.12, fill=GOLD)
picture(s, ASSETS / "banner.png", 0.4, 0.5, 12.5, 3.1)
text(s, 0.7, 3.9, 12, 0.9, "A*, Minimax, Alpha-Beta and Monte Carlo Tree Search", size=36, bold=True, align=PP_ALIGN.CENTER)
text(s, 0.7, 4.8, 12, 0.5, "From classical search to sampled game play: implementation, analysis and verification", size=20, color=GRAY, align=PP_ALIGN.CENTER)
text(s, 0.7, 5.6, 12, 0.5, "Manidip Debnath  |  Oakland University  |  Assignment 3", size=20, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
text(s, 0.7, 6.1, 12, 0.4, "Student coursework; not an official Oakland University publication", size=13, color=GRAY, align=PP_ALIGN.CENTER)
box(s, 0, 7.18, 13.333, 0.32, fill=INK)
s.notes_slide.notes_text_frame.text = "Opening: this deck summarises the repository: two notebooks, two reports, tested code."

# ---------------------------------------------------------------- 2 idea
s = new_slide("The idea", "Brainstorm: what is the most useful way to present this work?",
              "We considered a plain upload of two notebooks, a report-only submission and a full mini research project. We chose the third.")
table(s, 0.7, 1.6, 7.3, [
    ["Option considered", "Verdict"],
    ["Just the two notebooks", "Too thin: no evidence trail"],
    ["Report only", "Not reproducible"],
    ["Mini research project (chosen)", "Code + outputs + reports + tests"],
], col_w=[4.3, 3.0], size=15, row_h=0.55)
bullets(s, 8.4, 1.6, 4.5, 4.5, [
    "One question threads everything: how much does knowing more about the problem save?",
    "A*: heuristic knowledge",
    "Alpha-beta: pruning knowledge",
    "MCTS: no knowledge, only sampling",
], size=17)
text(s, 0.7, 4.3, 7.3, 1.6, "Goal: every number in the reports can be traced to a saved notebook output, and every graded line is covered by a test.", size=18, color=GRAY)

# ---------------------------------------------------------------- 3 scope
s = new_slide("Scope", "What is in, and what is deliberately out")
text(s, 0.7, 1.6, 5.8, 0.4, "In scope", size=22, bold=True, color=GOLD)
bullets(s, 0.7, 2.1, 5.8, 4.5, [
    "Graded blanks: astar_search, min_value, expand, backprop",
    "Route finding on a 20-city map (r1..r4)",
    "Tic-tac-toe: minimax, alpha-beta, depth-limited, MCTS",
    "Extracted outputs, two IEEE-style reports, this deck",
    "Tests and a CI check for the code",
], size=17)
text(s, 7.0, 1.6, 5.8, 0.4, "Out of scope", size=22, bold=True, color=GRAY)
bullets(s, 7.0, 2.1, 5.8, 4.5, [
    "Large maps, real road data, learned heuristics",
    "Games larger than 3x3",
    "Tuning MCTS (C = 1.4 kept as provided)",
    "Changing the provided scaffolding",
    "Claims beyond what the saved outputs show",
], size=17)

# ---------------------------------------------------------------- 4 pipeline
s = new_slide("Pipeline", "From course template to verified repository")
picture(s, ASSETS / "pipeline.png", 3.2, 1.35, 6.9, 5.75)

# ---------------------------------------------------------------- 5 A* graded
s = new_slide("Part 1: A* search", "One graded line, four optimal routes",
              "f(n) = g(n) + h(n). The weighted version in the template is the same line with a factor in front of h.")
code_box(s, 0.7, 1.6, 6.2, 1.6, "def astar_search(problem, h=None):\n    h = h or problem.h\n    return best_first_search(problem,\n        f=lambda n: g(n) + h(n))", size=15)
table(s, 0.7, 3.5, 6.2, [
    ["Problem", "A* cost", "A* exp.", "UCS exp."],
    ["r1  A to B", 418, 5, 12],
    ["r2  N to L", 910, 14, 18],
    ["r3  E to T", 805, 13, 19],
    ["r4  O to M", 445, 8, 11],
], col_w=[2.0, 1.4, 1.4, 1.4], size=15, row_h=0.5)
picture(s, A_FIG / "cell_36_fig_0.png", 7.2, 1.6, 5.7, 2.4)
bullets(s, 7.2, 4.2, 5.7, 2.8, [
    "A* is optimal on all four problems",
    "22% to 58% fewer expansions than UCS",
    "Greedy is cheaper but wrong: +7.7%, +32.6%, +4.0%, +28.5%",
], size=16)

# ---------------------------------------------------------------- 6 heuristic
s = new_slide("Part 1: why it is optimal", "The heuristic is verified, not assumed")
bullets(s, 0.7, 1.6, 5.6, 3.0, [
    "Admissibility violations: 0",
    "Consistency violations: 0 (all 20 goals)",
    "h / h* at start: 0.875, 0.335, 0.609, 0.541",
    "Tighter h means bigger saving over UCS",
], size=17)
table(s, 0.7, 4.3, 5.6, [
    ["Weight w", "Observation"],
    ["1.2", "r1 cost +7.7%"],
    ["3", "r4 cost +28.5%"],
    ["6", "r3 cost +4.0%"],
    ["up to 8", "r2 stays optimal"],
], col_w=[1.6, 4.0], size=14, row_h=0.45)
picture(s, A_FIG / "cell_38_fig_0.png", 6.6, 1.6, 6.3, 2.5)
picture(s, A_FIG / "cell_40_fig_0.png", 6.6, 4.2, 6.3, 2.8)

# ---------------------------------------------------------------- 7 minimax
s = new_slide("Part 2: minimax and alpha-beta", "Same answer, a fraction of the work",
              "All three searches return value 0: tic-tac-toe is a draw with perfect play.")
code_box(s, 0.7, 1.6, 6.0, 1.7, "# graded: 3 lines in min_value\nv2, _ = max_value(game.result(state, a))\nif v2 < v:\n    v, move = v2, a", size=15)
table(s, 0.7, 3.6, 6.0, [
    ["Algorithm", "result calls", "vs minimax"],
    ["Minimax", "549,945", "100%"],
    ["Alpha-beta", "23,177", "4.2%"],
    ["Depth-6 alpha-beta + cache", "3,838", "0.7%"],
], col_w=[3.0, 1.7, 1.3], size=15, row_h=0.5)
bullets(s, 7.1, 1.6, 5.8, 4.8, [
    "Minimax equals alpha-beta on 80 random positions (0 mismatches)",
    "Exhaustive check, every opponent reply:",
    "  188 games as X, 733 as O, worst result 0",
    "  so the perfect player never loses",
    "Depth-limited play vs random: zero losses from depth 5",
], size=17)

# ---------------------------------------------------------------- 8 values
s = new_slide("Part 2: what does minimax see?", "Value of every legal move in three positions")
picture(s, G_FIG / "cell_28_fig_0.png", 0.7, 1.5, 11.9, 4.2)
text(s, 0.7, 5.8, 12, 1.2, "Empty board: all moves draw. Middle: O is already lost, even the block loses to a double threat. Right: three moves win by force.", size=17, color=GRAY)

# ---------------------------------------------------------------- 9 MCTS
s = new_slide("Part 2: Monte Carlo tree search", "Select, expand, simulate, backpropagate",
              "UCB = U/N + C*sqrt(ln N_parent / N), C = 1.4. simulate returns -utility, so U/N is the success rate of the player who moved into the node.")
code_box(s, 0.7, 1.6, 6.0, 2.0, "for _ in range(N):\n    leaf = select(root)\n    child = expand(leaf)      # graded\n    result = simulate(game, child.state)\n    backprop(child, result)   # graded", size=15)
table(s, 0.7, 3.9, 6.0, [
    ["Opponent", "W / D / L", "Games"],
    ["Random", "46 / 1 / 3", 50],
    ["Perfect alpha-beta", "0 / 6 / 14", 20],
    ["Itself", "11 / 0 / 9", 20],
], col_w=[2.6, 2.2, 1.2], size=15, row_h=0.5)
picture(s, G_FIG / "cell_49_fig_0.png", 7.0, 1.6, 5.9, 2.2)
picture(s, G_FIG / "cell_53_fig_0.png", 7.0, 3.9, 5.9, 3.1)

# ---------------------------------------------------------------- 10 variants
s = new_slide("Part 2: why MCTS loses", "Two choices in the provided scaffolding, not the graded lines",
              "Only u > 0 adds to U, so a draw counts as a loss; and the move played is the highest-UCB child, which still includes the exploration bonus.")
table(s, 0.7, 1.7, 7.4, [
    ["Variant", "vs perfect (W/D/L)"],
    ["Provided: draw = 0, highest UCB", "0 / 6 / 10"],
    ["Draw = 0, most visited", "0 / 14 / 2"],
    ["Draw = 0.5, highest UCB", "0 / 10 / 6"],
    ["Draw = 0.5, most visited", "0 / 16 / 0"],
], col_w=[4.8, 2.6], size=16, row_h=0.6, bold_last=True)
bullets(s, 8.5, 1.7, 4.4, 4.5, [
    "Draws scored like losses: MCTS gambles for wins",
    "Highest-UCB child can be a noisy, rarely visited move",
    "Both changes together: a draw in every game",
], size=17)
text(s, 0.7, 5.2, 12, 1.2, "The graded function is unchanged; alternatives were tested in separate analysis code.", size=17, color=GRAY)

# ---------------------------------------------------------------- 11 verification
s = new_slide("Verification", "Every claim has a check")
table(s, 0.7, 1.6, 12.0, [
    ["Check", "Where", "Result"],
    ["A* equals Dijkstra optimum on r1..r4", "pytest, notebook test 1", "pass"],
    ["Heuristic admissible and consistent", "pytest, notebook cell 42", "0 violations"],
    ["Minimax equals alpha-beta", "pytest, notebook test 2", "pass"],
    ["Perfect player never loses (exhaustive)", "pytest, notebook test 3", "pass"],
    ["MCTS returns legal moves, beats random", "pytest, notebook tests 4 and 5", "pass"],
    ["Every notebook output extracted", "projects/*/outputs", "21 + 24 outputs"],
], col_w=[6.0, 3.8, 2.2], size=15, row_h=0.55)
text(s, 0.7, 5.7, 12, 1.0, "15 automated tests; a GitHub Actions workflow is included to run them on every push.", size=18, color=GRAY)

# ---------------------------------------------------------------- 12 map
s = new_slide("Repository map")
code_box(s, 0.7, 1.4, 6.0, 5.4,
         "assets/        banner, logos, pipeline\n"
         "docs/          brainstorm, scope, project map\n"
         "projects/\n"
         "  1_A-star/\n"
         "    notebook/  executed notebook\n"
         "    outputs/   code, text, tables, figures\n"
         "    report/    IEEE-style report (PDF + TeX)\n"
         "  2_Games_Minimax_MCTS/   (same layout)\n"
         "reports/       both PDFs in one place\n"
         "slides/        this deck\n"
         "src/           tested Python modules\n"
         "tests/         15 pytest tests\n"
         "tools/         deck builder", size=14)
bullets(s, 7.1, 1.4, 5.8, 5.4, [
    "Start with README.md",
    "Read docs/PROJECT_MAP.md for where every output lives",
    "Run: pip install -r requirements.txt, then pytest",
    "Rebuild a report: pdflatex report.tex (twice)",
], size=18)

# ---------------------------------------------------------------- 13 conclusion
s = new_slide("Conclusions and next steps")
text(s, 0.7, 1.5, 6.0, 0.4, "What we found", size=22, bold=True, color=GOLD)
bullets(s, 0.7, 2.0, 6.0, 4.8, [
    "A* with a verified heuristic gives optimal routes for 22 to 58% less work",
    "Alpha-beta cuts minimax work to 4.2% with the same value",
    "MCTS needs no heuristic but is only as good as its scoring and move rule",
], size=17)
text(s, 7.0, 1.5, 6.0, 0.4, "Next steps", size=22, bold=True, color=GRAY)
bullets(s, 7.0, 2.0, 6.0, 4.8, [
    "Move ordering for alpha-beta",
    "Evaluation function for the depth-limited player",
    "Tune the exploration constant C",
    "Larger boards and real map data",
], size=17)

out = ROOT / "slides/OU_AI_Search_and_Games.pptx"
out.parent.mkdir(exist_ok=True)
prs.save(out)
print("saved", out, "slides:", state["n"])
