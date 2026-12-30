//! Tables without printed lines, found by the empty space between their cells.
//!
//! **Consumer-side layout, not a Tesseract transcode.** The rule: from the right
//! edge of one cell to the left edge of the next there is empty space, in every
//! row of the table. The smallest of these spaces over all rows is the gap
//! between the two columns, and the border lies in the middle of it. Outside,
//! the table gets half of its smallest gap as a margin.
//!
//! It runs on the ink of the page BEFORE anything is read, because a table row
//! read as one line is misread across its empty space (`3,75` came out as
//! `000000.3,75`, and letters went missing). Each column is read on its own, and
//! the borders put the cells back into rows.
//!
//! Text set in columns has empty space between the columns too. What tells it
//! apart is that its lines fill their column; the cells of a table do not, or
//! the column is narrow (a number, a unit).
//!
//! How narrow a gap may be depends on how many rows it runs through. Words end at
//! the same place in a few lines by chance, but not in [`NARROW_ROWS`]; there a
//! gap only has to be wider than the page's own space between two letters
//! ([`word_space`]).

use crate::conncomp::conn_comp_bb;
use crate::xy_cut::{text_height, PageRect};

/// Every length below is in median glyph heights of the page.
///
/// The narrowest gap between two columns of a table of few rows. A word space is
/// about half of this, and in justified text up to 1.2.
const MIN_GAP: f32 = 1.25;
/// Word spaces of three or four lines line up by chance now and then. With fewer
/// rows than this every gap must be [`WIDE_GAP`].
const MANY_ROWS: usize = 5;
/// The narrowest gap in a table of few rows.
const WIDE_GAP: f32 = 2.0;
/// A gap no wider than a word space parts two columns when it runs through this
/// many rows. That many word spaces do not line up by chance.
const NARROW_ROWS: usize = 10;
/// Letter spaces and word spaces are looked for below this width.
const MAX_SPACE: f32 = 1.5;
/// A line of text running up or down the page has at least this many letters.
const MIN_SIDE: usize = 5;
/// The largest blank strip between two rows of one table.
const MAX_ROW_GAP: f32 = 4.0;
/// A row taller than this is not one line of text.
const MAX_ROW: f32 = 3.0;
/// A row lower than this is a dot, an accent or a dash, not a line of text.
const MIN_ROW: f32 = 0.5;
/// A column at least this wide can hold running text.
const PROSE_WIDTH: f32 = 12.0;
/// Running text fills this share of its column in at least half of its lines.
const PROSE_FILL: f32 = 0.7;
/// Two or more columns of running text that take this share of all columns are the
/// text of a page. What stands beside them are the numbers of its lines or of a
/// list. (The false tables of olmOCR-bench had 0.94 and 0.98.) One such column is
/// none: a table of contents is filled by its dots.
const PROSE_SHARE: f32 = 0.9;
/// Fewer rows with two or more cells are not a table.
const MIN_ROWS: usize = 3;
/// Fewer glyphs are not a page to measure text on.
const MIN_GLYPHS: usize = 20;

/// A table found on the page, in page pixels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoundTable {
    /// The table with its outer margin.
    pub rect: PageRect,
    /// The column borders from left to right, the two outer ones included.
    pub borders: Vec<usize>,
    /// Top and bottom of every row's ink.
    pub rows: Vec<(usize, usize)>,
    /// The spaces alone do not prove a table: there are two columns only, as in
    /// a letterhead, or every column is wide enough for text, as in a row of
    /// captions, or filled like text set in narrow columns. A column of values ([`holds_values`]) or printed lines do.
    pub unproven: bool,
}

impl FoundTable {
    /// The number of columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.borders.len() - 1
    }

    /// One rectangle per column, from border to border.
    #[must_use]
    pub fn columns(&self) -> Vec<PageRect> {
        self.borders
            .windows(2)
            .map(|b| PageRect {
                left: b[0],
                right: b[1],
                ..self.rect
            })
            .collect()
    }

    /// The row whose middle is nearest to `y`.
    #[must_use]
    pub fn row_at(&self, y: i32) -> usize {
        let off = |&(t, b): &(usize, usize)| ((t + b) as i32 - 2 * y).abs();
        (0..self.rows.len())
            .min_by_key(|&i| off(&self.rows[i]))
            .unwrap_or(0)
    }

    /// Whether the text of the cells, column by column, proves the table. Of two
    /// columns only the second counts: numbers in the first are a numbered list.
    #[must_use]
    pub fn proven_by(&self, columns: &[Vec<String>]) -> bool {
        let first = usize::from(self.cols() == 2);
        let values = |c: &Vec<String>| holds_values(c.iter().map(String::as_str));
        !self.unproven || columns.iter().skip(first).any(values)
    }

    /// Whether the point lies in the table.
    #[must_use]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        let r = self.rect;
        x >= r.left as i32 && x < r.right as i32 && y >= r.top as i32 && y < r.bottom as i32
    }
}

/// `[start, end)` on one axis.
type Span = (usize, usize);

/// One text row: its height on the page and the stretches of ink along it,
/// closed over every space too small to part two cells.
struct Row {
    y: Span,
    cells: Vec<Span>,
}

/// Joins overlapping spans and those less than `gap` apart. Sorts first.
fn join(mut spans: Vec<Span>, gap: usize) -> Vec<Span> {
    spans.sort_unstable();
    let mut out: Vec<Span> = Vec::new();
    for s in spans {
        match out.last_mut() {
            Some(last) if s.0 < last.1 + gap => last.1 = last.1.max(s.1),
            _ => out.push(s),
        }
    }
    out
}

/// A glyph: its extent across and down the page.
type Glyph = (Span, Span);

/// The space between each glyph and the next one on its line. Letters that touch
/// or overhang (a ligature, a kerned pair) have none.
fn spaces(glyphs: &[Glyph]) -> Vec<usize> {
    let mut sorted = glyphs.to_vec();
    sorted.sort_unstable();
    let next = |(i, a): (usize, &Glyph)| {
        sorted[i + 1..]
            .iter()
            .find(|b| b.0 .1 > a.0 .1 && b.1 .0 < a.1 .1 && a.1 .0 < b.1 .1)
            .and_then(|b| b.0 .0.checked_sub(a.0 .1))
    };
    let found = sorted.iter().enumerate().filter_map(next);
    found.filter(|&s| s > 0).collect()
}

/// The narrowest space on this page that parts two words and not two letters:
/// where the spaces fall into two groups (Otsu's threshold over their widths).
fn word_space(glyphs: &[Glyph], text: f32) -> Option<usize> {
    let max = (MAX_SPACE * text) as usize;
    let mut hist = vec![0f64; max + 1];
    for s in spaces(glyphs).into_iter().filter(|&s| s <= max) {
        hist[s] += 1.0;
    }
    let all: f64 = hist.iter().sum();
    let sum: f64 = hist.iter().enumerate().map(|(s, n)| s as f64 * n).sum();
    let (mut n, mut part, mut best) = (0.0, 0.0, (0.0, None));
    for (s, count) in hist.iter().enumerate() {
        n += count;
        part += s as f64 * count;
        let between = (sum * n - part * all).powi(2) / (n * (all - n));
        if between.is_finite() && between > best.0 {
            best = (between, Some(s + 1));
        }
    }
    best.1
}

/// Drops the letters of lines that run up or down the page (the name of a group
/// of rows, set sideways): one below the other at the distance of letters, with
/// no other glyph beside them. They stretch over the rows and would join them.
/// A column of single digits has one to a row, and stays.
fn without_side_text(glyphs: &mut Vec<Glyph>, text: f32, word: usize) {
    glyphs.sort_unstable_by_key(|g| g.1);
    let tallest = glyphs.iter().map(|g| g.1 .1 - g.1 .0).max().unwrap_or(0);
    let near = |a: Span, b: Span, d: usize| a.0 < b.1 + d && b.0 < a.1 + d;
    let alone: Vec<Glyph> = glyphs
        .iter()
        .filter(|a| {
            let beside = |b: &Glyph| near(a.0, b.0, word) && !near(a.0, b.0, 0);
            // Only those that can reach `a`: this runs for every glyph of the page.
            let from = glyphs.partition_point(|b| b.1 .0 + tallest <= a.1 .0);
            let rows = glyphs[from..].iter().take_while(|b| b.1 .0 < a.1 .1);
            !rows.into_iter().any(|b| beside(b) && near(a.1, b.1, 0))
        })
        .copied()
        .collect();
    let mut lines: Vec<Vec<Glyph>> = Vec::new();
    for g in alone {
        let above = |l: &&mut Vec<Glyph>| {
            let last = l[l.len() - 1];
            near(last.0, g.0, 0) && g.1 .0 < last.1 .1 + word
        };
        match lines.iter_mut().find(above) {
            Some(line) => line.push(g),
            None => lines.push(vec![g]),
        }
    }
    lines.retain(|l| l.len() >= MIN_SIDE);
    if lines.is_empty() {
        return;
    }
    let mut rest = glyphs.clone();
    rest.retain(|g| !lines.iter().any(|l| l.contains(g)));
    let on = |g: &Glyph, r: &Row| near(g.1, r.y, 0);
    // Whether `g`, a glyph of `l`, has exactly one of `rows` beside it, and alone.
    let own_row = |g: &Glyph, l: &[Glyph], rows: &[Row]| {
        let mut at = rows.iter().filter(|r| on(g, r));
        let one = at.next().filter(|_| at.next().is_none());
        one.is_some_and(|r| l.iter().filter(|g| on(g, r)).count() == 1)
    };
    // The rows of the text, and those of each such line: columns of single digits
    // may have nothing but each other beside them.
    lines.push(rest);
    let rows: Vec<Vec<Row>> = lines.iter().map(|l| text_rows(l, text, word)).collect();
    lines.pop();
    let mut i = 0..;
    lines.retain(|l| {
        let me = i.next();
        let others = || rows.iter().enumerate().filter(|(k, _)| Some(*k) != me);
        let in_row = |g: &&Glyph| others().any(|(_, rows)| own_row(g, l, rows));
        2 * l.iter().filter(in_row).count() < l.len()
    });
    let side = lines.concat();
    glyphs.retain(|g| !side.contains(g));
}

/// The glyphs of the page, without printed lines.
fn glyphs(binary: &[u8], w: usize, h: usize, text: f32) -> Vec<Glyph> {
    conn_comp_bb(binary, w, h, 8)
        .into_iter()
        .filter(|c| c.w > 2 || c.h > 2)
        // A printed line under a heading or a total is not a cell.
        .filter(|c| !(c.w as f32 > 8.0 * text && (c.h as f32) < 0.4 * text))
        .map(|c| {
            let (x, y) = (c.x.max(0) as usize, c.y.max(0) as usize);
            ((x, x + c.w as usize), (y, y + c.h as usize))
        })
        .collect()
}

/// The text rows of the page, top to bottom. Glyphs on a row less than `gap`
/// apart are one cell, unless they are all specks: dirt on the paper would be a column
/// of its own and end the table there.
fn text_rows(boxes: &[Glyph], text: f32, gap: usize) -> Vec<Row> {
    let low = (MIN_ROW * text) as usize;
    let mut bands: Vec<Span> = Vec::new();
    for b in join(boxes.iter().map(|b| b.1).collect(), 1) {
        // The dots of an umlaut stand apart from the line they belong to.
        match bands.last_mut() {
            Some(last)
                if (b.1 - b.0 < low || last.1 - last.0 < low)
                    && b.0 - last.1 <= (0.4 * text) as usize =>
            {
                last.1 = b.1;
            }
            _ => bands.push(b),
        }
    }
    bands
        .into_iter()
        .filter(|b| b.1 - b.0 >= low)
        .map(|y| {
            let on = |b: &&Glyph| b.1 .0 >= y.0 && b.1 .1 <= y.1;
            let ink: Vec<&Glyph> = boxes.iter().filter(on).collect();
            let mut cells = join(ink.iter().map(|b| b.0).collect(), gap);
            let mark = |b: &&&Glyph| (b.0 .1 - b.0 .0).max(b.1 .1 - b.1 .0) >= low;
            let marks: Vec<usize> = ink.iter().filter(mark).map(|b| b.0 .0).collect();
            cells.retain(|c| marks.iter().any(|x| (c.0..c.1).contains(x)));
            Row { y, cells }
        })
        .filter(|row| !row.cells.is_empty())
        .collect()
}

/// The part of `row` that lies in `col`, or `None` for an empty cell.
fn cell_in(row: &Row, col: Span) -> Option<Span> {
    let mut inside = row.cells.iter().filter(|c| c.0 >= col.0 && c.1 <= col.1);
    let first = *inside.next()?;
    Some((first.0, inside.next_back().map_or(first.1, |c| c.1)))
}

/// How much of `col` its cells fill, at the median.
fn fill(rows: &[Row], col: Span) -> f32 {
    let mut cells: Vec<usize> = rows
        .iter()
        .filter_map(|r| cell_in(r, col))
        .map(|s| s.1 - s.0)
        .collect();
    cells.sort_unstable();
    cells.get(cells.len() / 2).copied().unwrap_or(0) as f32 / (col.1 - col.0) as f32
}

/// Whether running text fits into `col`.
fn is_wide(col: Span, text: f32) -> bool {
    (col.1 - col.0) as f32 >= PROSE_WIDTH * text
}

/// Whether `cols` look like text set in columns: more than half of them are
/// wide enough for running text and filled by it, or two and more take nearly all
/// of the width ([`PROSE_SHARE`]). (One of two may be: the long labels of a list,
/// whose values are checked once they are read.)
fn is_prose(rows: &[Row], cols: &[Span], text: f32) -> bool {
    let width = |c: &Span| c.1 - c.0;
    let filled: Vec<usize> = cols
        .iter()
        .filter(|c| is_wide(**c, text) && fill(rows, **c) >= PROSE_FILL)
        .map(width)
        .collect();
    let all: usize = cols.iter().map(width).sum();
    let share = filled.iter().sum::<usize>() as f32 / all.max(1) as f32;
    2 * filled.len() > cols.len() || (filled.len() >= 2 && share >= PROSE_SHARE)
}

/// The best table in `rows[from..to]`: `(first, last + 1, columns)`. Its gaps are
/// at least `gap` wide; in fewer than `many` rows they must be [`WIDE_GAP`].
fn best_table(
    rows: &[Row],
    (from, to): (usize, usize),
    text: f32,
    gap: usize,
    many: usize,
) -> Option<(usize, usize, Vec<Span>)> {
    let mut best: Option<(usize, usize, usize, Vec<Span>)> = None;
    for i in from..to {
        // The ink of all rows from `i` on, laid on top of each other. What stays
        // empty is empty in every row, so its width is the smallest space.
        let mut ink: Vec<Span> = Vec::new();
        for j in i..to {
            let row = &rows[j];
            let too_far = j > i && (row.y.0 - rows[j - 1].y.1) as f32 > MAX_ROW_GAP * text;
            if too_far || (row.y.1 - row.y.0) as f32 > MAX_ROW * text {
                break;
            }
            ink.extend(&row.cells);
            ink = join(ink, gap);
            if ink.len() < 2 {
                break;
            }
            let full = rows[i..=j]
                .iter()
                .filter(|r| ink.iter().filter(|c| cell_in(r, **c).is_some()).count() >= 2)
                .count();
            let score = full * (ink.len() - 1);
            // One cell alone is no column: a title over the table stands apart
            // from its columns now and then.
            let held = ink.iter().all(|c| {
                let cells = rows[i..=j].iter().filter(|r| cell_in(r, *c).is_some());
                cells.count() >= 2
            });
            let wide = |c: &[Span]| (c[1].0 - c[0].1) as f32 >= WIDE_GAP * text;
            if held
                && (full >= many || ink.windows(2).all(wide))
                && full >= MIN_ROWS
                && 3 * full >= 2 * (j + 1 - i)
                && best.as_ref().is_none_or(|b| score > b.0)
                && !is_prose(&rows[i..=j], &ink, text)
            {
                best = Some((score, i, j + 1, ink.clone()));
            }
        }
    }
    best.map(|(_, i, j, cols)| (i, j, cols))
}

/// How much of the print in `binary` stands in stretches long enough for running
/// text, `0..=1`. A stretch is glyphs side by side with no more than [`MIN_GAP`]
/// between them; it needs no rows, which columns set beside each other do not
/// share. `None` without enough glyphs.
#[must_use]
pub fn running_text(binary: &[u8], w: usize, h: usize) -> Option<f32> {
    let text = text_height(binary, w, h, MIN_GLYPHS)? as f32;
    let mut glyphs = glyphs(binary, w, h, text);
    // A frame, a picture or a rule down the page is no print.
    glyphs.retain(|g| ((g.1 .1 - g.1 .0) as f32) <= MAX_ROW * text);
    glyphs.sort_unstable();
    let gap = (MIN_GAP * text) as usize;
    let near = |a: Span, b: Span| a.0 < b.1 && b.0 < a.1;
    let mut stretches: Vec<(Span, Span)> = Vec::new();
    // Those a glyph further right can still reach.
    let mut open: Vec<usize> = Vec::new();
    for (x, y) in glyphs {
        open.retain(|&i| stretches[i].0 .1 + gap > x.0);
        // The last letter of a stretch says on which line it is.
        match open.iter().find(|&&i| near(stretches[i].1, y)) {
            Some(&i) => {
                stretches[i].0 .1 = stretches[i].0 .1.max(x.1);
                if (y.1 - y.0) as f32 >= MIN_ROW * text {
                    stretches[i].1 = y;
                }
            }
            None => {
                open.push(stretches.len());
                stretches.push((x, y));
            }
        }
    }
    let widths = stretches.iter().map(|(x, _)| (x.1 - x.0) as f32);
    let long = widths.clone().filter(|w| *w >= PROSE_WIDTH * text);
    let all: f32 = widths.sum();
    (all > 0.0).then(|| long.sum::<f32>() / all)
}

/// The rows of a page, with cells parted by wide gaps and by word spaces.
struct Page {
    w: usize,
    h: usize,
    text: f32,
    gap: usize,
    word: usize,
    rows: Vec<Row>,
    narrow_rows: Vec<Row>,
    /// Rows whose columns, as close as words, were read and made no table.
    refused: Vec<Span>,
}

impl Page {
    /// Adds the tables in `rows[from..to]` that `read` confirms, top to bottom.
    fn tables<T, E>(
        &mut self,
        (from, to): Span,
        read: &mut impl FnMut(&FoundTable) -> Result<Option<T>, E>,
        out: &mut Vec<(FoundTable, T)>,
    ) -> Result<(), E> {
        let wide = best_table(&self.rows, (from, to), self.text, self.gap, MANY_ROWS);
        // Columns set as close as words. A range (`13.5 - 17.5`) has word spaces
        // in line too, so the wide gaps win unless they miss most of the table.
        while let Some(narrow) = self
            .narrow((from, to))
            .filter(|n| wide.as_ref().is_none_or(|t| n.1 - n.0 > 2 * (t.1 - t.0)))
        {
            let rows = (narrow.0, narrow.1);
            let table = self.table(narrow, true);
            if let Some(cells) = read(&table)? {
                self.tables((from, rows.0), read, out)?;
                out.push((table, cells));
                return self.tables((rows.1, to), read, out);
            }
            self.refused.push(rows);
        }
        let Some(wide) = wide else {
            return Ok(());
        };
        let rows = (wide.0, wide.1);
        let table = self.table(wide, false);
        let cells = read(&table)?;
        self.tables((from, rows.0), read, out)?;
        out.extend(cells.map(|c| (table, c)));
        self.tables((rows.1, to), read, out)
    }

    /// The longest table in `rows[from..to]` whose columns stand as close as
    /// words, in rows not refused yet.
    fn narrow(&self, (from, to): Span) -> Option<(usize, usize, Vec<Span>)> {
        let refused = |i: usize| self.refused.iter().any(|r| (r.0..r.1).contains(&i));
        let free: Vec<usize> = (from..to).filter(|&i| !refused(i)).collect();
        free.chunk_by(|a, b| a + 1 == *b)
            .filter_map(|c| {
                let part = (c[0], c[c.len() - 1] + 1);
                best_table(&self.narrow_rows, part, self.text, self.word, NARROW_ROWS)
            })
            .filter(|n| n.1 - n.0 >= NARROW_ROWS)
            .max_by_key(|n| n.1 - n.0)
    }

    fn table(&self, (i, j, cols): (usize, usize, Vec<Span>), is_narrow: bool) -> FoundTable {
        let (rows, text) = (&self.rows, self.text);
        let gaps: Vec<Span> = cols.windows(2).map(|c| (c[0].1, c[1].0)).collect();
        let margin = gaps.iter().map(|g| g.1 - g.0).min().unwrap_or(0) / 2;
        let left = cols[0].0.saturating_sub(margin);
        let right = (cols[cols.len() - 1].1 + margin).min(self.w);
        // Half of the space to the next row at most, so no other text gets in.
        let above = if i > 0 { rows[i - 1].y.1 } else { 0 };
        let below = rows.get(j).map_or(self.h, |r| r.y.0);
        let (top, bottom) = (rows[i].y.0, rows[j - 1].y.1);
        let mut borders = vec![left];
        borders.extend(gaps.iter().map(|g| (g.0 + g.1) / 2));
        borders.push(right);
        FoundTable {
            rect: PageRect {
                left,
                top: top - margin.min((top - above) / 2),
                right,
                bottom: bottom + margin.min((below - bottom) / 2),
            },
            borders,
            rows: rows[i..j].iter().map(|r| r.y).collect(),
            unproven: is_narrow
                || cols.len() == 2
                || cols
                    .iter()
                    .all(|&c| is_wide(c, text) || fill(&rows[i..j], c) >= PROSE_FILL),
        }
    }
}

/// The tables of a binarized page (ink = 0), top to bottom.
///
/// Those marked [`FoundTable::unproven`] are candidates only.
#[must_use]
pub fn find_tables(binary: &[u8], w: usize, h: usize) -> Vec<FoundTable> {
    let all = |_: &FoundTable| Ok::<_, std::convert::Infallible>(Some(()));
    let Ok(tables) = read_tables(binary, w, h, all);
    tables.into_iter().map(|(t, ())| t).collect()
}

/// The tables of a binarized page that `read` confirms, with what it returned.
/// Where it refuses one whose columns stand as close as words, the page is
/// searched again without it.
///
/// # Errors
/// The first error of `read`.
pub fn read_tables<T, E>(
    binary: &[u8],
    w: usize,
    h: usize,
    mut read: impl FnMut(&FoundTable) -> Result<Option<T>, E>,
) -> Result<Vec<(FoundTable, T)>, E> {
    let mut out = Vec::new();
    let Some(text) = text_height(binary, w, h, MIN_GLYPHS) else {
        return Ok(out);
    };
    let text = text as f32;
    let mut glyphs = glyphs(binary, w, h, text);
    let gap = (MIN_GAP * text).ceil() as usize;
    let word = word_space(&glyphs, text).unwrap_or(gap).min(gap);
    without_side_text(&mut glyphs, text, word);
    let mut page = Page {
        w,
        h,
        text,
        gap,
        word,
        rows: text_rows(&glyphs, text, gap),
        narrow_rows: text_rows(&glyphs, text, word),
        refused: Vec::new(),
    };
    page.tables((0, page.rows.len()), &mut read, &mut out)?;
    Ok(out)
}

/// Whether a column holds values: at least three in five of its cells are mostly
/// digits. Tells `Rechnungsdatum | 12.11.2026` from the two halves of a
/// letterhead, and from two columns of text with numbers in it.
#[must_use]
pub fn holds_values<'a>(cells: impl IntoIterator<Item = &'a str>) -> bool {
    let (mut all, mut data) = (0, 0);
    for c in cells {
        all += 1;
        let digits = c.chars().filter(char::is_ascii_digit).count();
        let letters = c.chars().filter(|c| c.is_alphabetic()).count();
        data += usize::from(digits > 0 && digits >= letters);
    }
    all > 0 && 5 * data >= 3 * all
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 900;
    const H: usize = 600;

    /// Rows of cells `(left, letters)` on a blank page. A letter is a hollow box
    /// of 10x14 px with 4 px to the next, so a cell of `n` is `14 n - 4` wide.
    fn page(rows: &[&[(usize, usize)]], pitch: usize) -> Vec<u8> {
        let mut p = vec![255u8; W * H];
        for (r, row) in rows.iter().enumerate() {
            for &(left, letters) in *row {
                for x0 in (0..letters).map(|i| left + 14 * i) {
                    for (y, x) in (0..14).flat_map(|y| (0..10).map(move |x| (y, x))) {
                        if !(2..12).contains(&y) || !(2..8).contains(&x) {
                            p[(40 + r * pitch + y) * W + x0 + x] = 0;
                        }
                    }
                }
            }
        }
        p
    }

    const LAB: [&[(usize, usize)]; 5] = [
        &[(40, 9), (300, 8), (500, 7)],
        &[(40, 10), (300, 3), (500, 4)],
        &[(40, 7), (300, 2), (500, 5)],
        &[(40, 6), (300, 3), (500, 6)],
        &[(40, 8), (300, 3), (500, 5)],
    ];

    /// The border is the middle of the SMALLEST space between two columns over
    /// all rows, and the outer margin is half of the smallest gap.
    #[test]
    fn borders_lie_in_the_middle_of_the_smallest_space() {
        let found = find_tables(&page(&LAB, 40), W, H);
        assert_eq!(found.len(), 1);
        // Widest cells: 40..176 (10 letters), 300..408 (8), 500..594 (7).
        // Gaps 124 and 92, so the margin is 46, cut off at the page's edge.
        assert_eq!(
            found[0].borders,
            [0, (176 + 300) / 2, (408 + 500) / 2, 594 + 46]
        );
        assert_eq!(found[0].rows.len(), 5);
    }

    /// Text in three columns has empty space between them as well.
    #[test]
    fn text_set_in_columns_is_no_table() {
        let line: &[(usize, usize)] = &[(20, 18), (310, 17), (600, 18)];
        let last: &[(usize, usize)] = &[(20, 9), (310, 17), (600, 12)];
        assert!(find_tables(&page(&[line, line, line, line, last], 24), W, H).is_empty());
    }

    /// The numbers of lines beside two columns of text are no column of values.
    /// Disable: `is_prose` without `PROSE_SHARE`.
    #[test]
    fn line_numbers_beside_text_make_no_table() {
        let line: &[(usize, usize)] = &[(10, 2), (80, 23), (440, 23), (820, 2)];
        assert!(find_tables(&page(&[line; 8], 24), W, H).is_empty());
    }

    /// Dots fill the titles' column up to the page numbers. Disable: one column is
    /// enough for `PROSE_SHARE`.
    #[test]
    fn a_table_of_contents_is_a_table() {
        let line: &[(usize, usize)] = &[(10, 2), (80, 49), (820, 2)];
        assert_eq!(find_tables(&page(&[line; 8], 24), W, H)[0].cols(), 3);
    }

    /// A speck beside one row is no column. Disable: `text_rows` keeps all cells.
    #[test]
    fn a_speck_does_not_end_a_table() {
        let mut p = page(&LAB, 40);
        for (y, x) in (0..4).flat_map(|y| (0..4).map(move |x| (y, x))) {
            p[(40 + 2 * 40 + y + 5) * W + 800 + x] = 0;
        }
        let found = find_tables(&p, W, H);
        assert_eq!((found[0].cols(), found[0].rows.len()), (3, 5));
    }

    /// A heading over the table and a paragraph under it stay outside, and a
    /// cell of two lines stays inside.
    #[test]
    fn a_table_ends_where_the_text_begins() {
        let mut rows: Vec<&[(usize, usize)]> = vec![&[(40, 8)]];
        rows.extend(LAB);
        rows.insert(4, &[(40, 5)]);
        rows.push(&[(40, 58)]);
        rows.push(&[(40, 55)]);
        let found = find_tables(&page(&rows, 40), W, H);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].cols(), found[0].rows.len()), (3, 6));
        assert_eq!(found[0].rows[0].0, 80, "starts below the heading");
    }

    /// A title whose words stand in none of the columns does not add one.
    #[test]
    fn one_cell_alone_is_no_column() {
        let mut rows: Vec<&[(usize, usize)]> = vec![&[(40, 9), (210, 5), (500, 4)]];
        rows.extend(LAB);
        let found = find_tables(&page(&rows, 40), W, H);
        assert_eq!((found[0].cols(), found[0].rows.len()), (3, 5));
    }

    /// Two aligned rows happen by chance; three are a table.
    #[test]
    fn two_rows_are_no_table() {
        assert!(find_tables(&page(&LAB[..2], 40), W, H).is_empty());
        assert_eq!(find_tables(&page(&LAB[..3], 40), W, H).len(), 1);
    }

    /// A gap of a letter and a half proves a table in five rows, not in three.
    #[test]
    fn few_rows_need_wide_gaps() {
        let row: &[(usize, usize)] = &[(40, 4), (115, 3), (176, 5)];
        let short: &[(usize, usize)] = &[(40, 2), (115, 2), (176, 3)];
        assert!(find_tables(&page(&[row, short, row], 40), W, H).is_empty());
        let five = [row, short, row, short, short];
        assert_eq!(find_tables(&page(&five, 40), W, H)[0].cols(), 3);
    }

    /// Captions side by side leave space between them and do not fill it.
    #[test]
    fn a_row_of_captions_is_unproven() {
        let captions: [&[(usize, usize)]; 4] = [
            &[(20, 16), (310, 8), (600, 9)],
            &[(20, 8), (310, 16), (600, 7)],
            &[(20, 7), (310, 9), (600, 16)],
            &[(20, 9), (310, 7), (600, 8)],
        ];
        assert!(find_tables(&page(&captions, 24), W, H)[0].unproven);
        assert!(!find_tables(&page(&LAB, 40), W, H)[0].unproven);
    }

    /// Text in columns too narrow for [`is_prose`] fills them all the same.
    #[test]
    fn text_in_narrow_columns_is_unproven() {
        let line: &[(usize, usize)] = &[(40, 9), (220, 8), (400, 9)];
        let short: &[(usize, usize)] = &[(40, 7), (220, 9), (400, 8)];
        let rows = [line, short, line, short, line];
        let found = find_tables(&page(&rows, 24), W, H);
        assert_eq!(found[0].cols(), 3, "the spaces alone look like a table");
        assert!(found[0].unproven);
    }

    /// Customer numbers before names prove a table, the numbers of a list do not.
    #[test]
    fn values_in_the_first_column_prove_three_columns_not_two() {
        let column = |cell: &str| vec![cell.to_string(); 5];
        let (number, name) = (column("104711"), column("Muster"));
        let line: &[(usize, usize)] = &[(40, 9), (220, 9), (400, 9)];
        let three = &find_tables(&page(&[line; 5], 24), W, H)[0];
        assert!(three.unproven);
        assert!(three.proven_by(&[number.clone(), name.clone(), name.clone()]));
        assert!(!three.proven_by(&[name.clone(), name.clone(), name.clone()]));
        let list: &[(usize, usize)] = &[(40, 6), (220, 9)];
        let two = &find_tables(&page(&[list; 5], 40), W, H)[0];
        assert!(!two.proven_by(&[number.clone(), name.clone()]));
        assert!(two.proven_by(&[name, number]));
    }

    /// Twelve rows of a name and four numbers, 10 px apart: a word space here, the
    /// letters being 4 px apart. `left` is where the first number starts.
    fn close_columns(rows: usize) -> Vec<Vec<(usize, usize)>> {
        let row = |r: usize| {
            let name = [(100, 5 + r % 3), (208, 3)];
            let numbers = (0..4).map(|c| (260 + 62 * c, 4 - (r + c) % 2));
            name.into_iter().chain(numbers).collect()
        };
        (0..rows).map(row).collect()
    }

    fn find(rows: &[Vec<(usize, usize)>], pitch: usize) -> Vec<FoundTable> {
        let rows: Vec<&[(usize, usize)]> = rows.iter().map(Vec::as_slice).collect();
        find_tables(&page(&rows, pitch), W, H)
    }

    /// A gap no wider than a word space parts columns in many rows, not in few.
    #[test]
    fn many_rows_prove_a_narrow_gap() {
        let found = find(&close_columns(12), 24);
        assert_eq!((found.len(), found[0].rows.len()), (1, 12));
        assert_eq!(found[0].cols(), 6);
        assert!(found[0].unproven, "a column of values has to confirm it");
        assert!(find(&close_columns(6), 24).is_empty());
    }

    /// Four rows have wide gaps, and of twelve others, two of these among them, the
    /// columns stand close. When the text of the twelve makes no table, the four are
    /// still one, wherever they lie.
    #[test]
    fn a_refused_close_table_leaves_the_wide_one() {
        let read = |rows: &[Vec<(usize, usize)>], confirmed: fn(&FoundTable) -> bool| {
            let rows: Vec<&[(usize, usize)]> = rows.iter().map(Vec::as_slice).collect();
            let read = |t: &FoundTable| Ok::<_, ()>(confirmed(t).then_some(()));
            let kept = read_tables(&page(&rows, 24), W, H, read).unwrap();
            kept.iter()
                .map(|(t, ())| (t.cols(), t.rows.len()))
                .collect::<Vec<_>>()
        };
        let close = vec![(100, 5), (176, 5), (252, 5)];
        let both = vec![(100, 2), (176, 2), (252, 5)];
        let wide = vec![(100, 2), (158, 3), (252, 5)];
        let within = [
            vec![close.clone(); 4],
            vec![both.clone(); 4],
            vec![close.clone(); 4],
        ]
        .concat();
        let above = [vec![wide; 2], vec![both; 2], vec![close; 10]].concat();
        let below: Vec<_> = above.iter().rev().cloned().collect();
        for rows in [within, above, below] {
            assert_eq!(read(&rows, |_| true), [(3, 12)]);
            assert_eq!(read(&rows, |t| t.rows.len() < 12), [(3, 4)]);
            assert!(read(&rows, |_| false).is_empty());
        }
    }

    /// Words of a text do not end at the same place in line after line.
    #[test]
    fn many_lines_of_text_are_no_table() {
        let mut n = 7u32;
        let mut line = || {
            let mut x = 40;
            let mut words = Vec::new();
            while x < 700 {
                n = n.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let letters = 2 + (n >> 16) as usize % 8;
                words.push((x, letters));
                x += 14 * letters + 6;
            }
            words
        };
        let text: Vec<_> = (0..22).map(|_| line()).collect();
        assert!(find(&text, 24).is_empty());
    }

    /// The word spaces inside `13.5 - 17.5` stand in line in every row, and are no
    /// borders: the wide gaps explain the table.
    #[test]
    fn a_column_of_ranges_stays_one_column() {
        let row = vec![(40, 9), (300, 4), (364, 1), (388, 4)];
        let found = find(&vec![row; 14], 24);
        assert_eq!((found[0].cols(), found[0].rows.len()), (2, 14));
    }

    /// The name of a group of rows, set sideways beside them, joins no rows.
    #[test]
    fn side_text_does_not_join_the_rows() {
        let rows = close_columns(12);
        let rows: Vec<&[(usize, usize)]> = rows.iter().map(Vec::as_slice).collect();
        let mut p = page(&rows, 24);
        for y0 in (0..12).map(|i| 90 + 14 * i) {
            for (y, x) in (0..10).flat_map(|y| (0..14).map(move |x| (y, x))) {
                if !(2..8).contains(&y) || !(2..12).contains(&x) {
                    p[(y0 + y) * W + 40 + x] = 0;
                }
            }
        }
        let found = find_tables(&p, W, H);
        assert_eq!((found[0].cols(), found[0].rows.len()), (6, 12));
        assert!(found[0].rect.left > 54, "the side text stays outside");
    }

    /// A column of single digits runs down the page too, one digit to a row.
    #[test]
    fn a_column_of_single_digits_is_no_side_text() {
        let found = find(&vec![vec![(40, 3), (160, 1)]; 8], 24);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].cols(), found[0].rows.len()), (2, 8));
        // Nor are several of them with nothing else on their rows.
        let found = find(&vec![vec![(40, 1), (160, 1), (280, 1)]; 8], 24);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].cols(), found[0].rows.len()), (3, 8));
        // Nor when each row has its second one in another column, as in a tick list.
        let ticks = |r: usize| vec![(40, 1), (160 + 120 * (r / 5), 1)];
        let found = find(&(0..15).map(ticks).collect::<Vec<_>>(), 24);
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].cols(), found[0].rows.len()), (4, 15));
    }

    /// The two groups are letter spaces of 3 px and word spaces of 9. Letters that
    /// touch or overhang are a ligature and no space.
    #[test]
    fn letters_and_words_are_told_apart_by_the_page() {
        let mut glyphs = Vec::new();
        for line in 0..6 {
            let mut x = 0;
            for i in 0..30 {
                glyphs.push(((x, x + 10), (20 * line, 20 * line + 14)));
                x += match i % 5 {
                    0 => 10, // touching
                    1 => 8,  // overhanging
                    4 => 19,
                    _ => 13,
                };
            }
        }
        let word = word_space(&glyphs, 14.0).expect("two groups");
        assert!((4..=9).contains(&word), "{word}");
        assert!(!spaces(&glyphs).contains(&0));
        assert_eq!(spaces(&glyphs).iter().filter(|&&s| s == 9).count(), 30);
    }

    #[test]
    fn a_letterhead_is_no_list_of_values() {
        assert!(holds_values(["4711", "12.11.2026", "offen", "779,50"]));
        assert!(!holds_values([
            "Telefon 0711 123456",
            "info@muster.de",
            "www.muster.de"
        ]));
        assert!(!holds_values([
            "The bill came to 42 dollars.",
            "Room 12 is on floor 3."
        ]));
        assert!(!holds_values([]));
    }
}
