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

use crate::conncomp::conn_comp_bb;
use crate::xy_cut::{text_height, PageRect};

/// Every length below is in median glyph heights of the page.
///
/// The narrowest gap between two columns. A word space is about half of this, and
/// in justified text up to 1.2.
const MIN_GAP: f32 = 1.25;
/// Word spaces of three or four lines line up by chance now and then. With fewer
/// rows than this every gap must be [`WIDE_GAP`].
const MANY_ROWS: usize = 5;
/// The narrowest gap in a table of few rows.
const WIDE_GAP: f32 = 2.0;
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

/// The text rows of the page, top to bottom.
fn text_rows(binary: &[u8], w: usize, h: usize, text: f32) -> Vec<Row> {
    let boxes: Vec<(Span, Span)> = conn_comp_bb(binary, w, h, 8)
        .into_iter()
        .filter(|c| c.w > 2 || c.h > 2)
        // A printed line under a heading or a total is not a cell.
        .filter(|c| !(c.w as f32 > 8.0 * text && (c.h as f32) < 0.4 * text))
        .map(|c| {
            let (x, y) = (c.x.max(0) as usize, c.y.max(0) as usize);
            ((x, x + c.w as usize), (y, y + c.h as usize))
        })
        .collect();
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
    let gap = (MIN_GAP * text).ceil() as usize;
    bands
        .into_iter()
        .filter(|b| b.1 - b.0 >= low)
        .map(|y| {
            let ink = boxes
                .iter()
                .filter(|b| b.1 .0 >= y.0 && b.1 .1 <= y.1)
                .map(|b| b.0)
                .collect();
            Row {
                y,
                cells: join(ink, gap),
            }
        })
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
/// wide enough for running text and filled by it. (One of two may be: the long
/// labels of a list, whose values are checked once they are read.)
fn is_prose(rows: &[Row], cols: &[Span], text: f32) -> bool {
    let filled = cols
        .iter()
        .filter(|c| is_wide(**c, text) && fill(rows, **c) >= PROSE_FILL)
        .count();
    2 * filled > cols.len()
}

/// The best table in `rows[from..to]`: `(first, last + 1, columns)`.
fn best_table(
    rows: &[Row],
    from: usize,
    to: usize,
    text: f32,
) -> Option<(usize, usize, Vec<Span>)> {
    let gap = (MIN_GAP * text).ceil() as usize;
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
                && (full >= MANY_ROWS || ink.windows(2).all(wide))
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

/// The tables of a binarized page (ink = 0), top to bottom.
///
/// Those marked [`FoundTable::unproven`] are candidates only.
#[must_use]
pub fn find_tables(binary: &[u8], w: usize, h: usize) -> Vec<FoundTable> {
    let Some(text) = text_height(binary, w, h, MIN_GLYPHS) else {
        return Vec::new();
    };
    let text = text as f32;
    let rows = text_rows(binary, w, h, text);
    let mut out = Vec::new();
    let mut open = vec![(0, rows.len())];
    while let Some((from, to)) = open.pop() {
        let Some((i, j, cols)) = best_table(&rows, from, to, text) else {
            continue;
        };
        open.push((from, i));
        open.push((j, to));
        let gaps: Vec<Span> = cols.windows(2).map(|c| (c[0].1, c[1].0)).collect();
        let margin = gaps.iter().map(|g| g.1 - g.0).min().unwrap_or(0) / 2;
        let left = cols[0].0.saturating_sub(margin);
        let right = (cols[cols.len() - 1].1 + margin).min(w);
        // Half of the space to the next row at most, so no other text gets in.
        let above = if i > 0 { rows[i - 1].y.1 } else { 0 };
        let below = rows.get(j).map_or(h, |r| r.y.0);
        let (top, bottom) = (rows[i].y.0, rows[j - 1].y.1);
        let mut borders = vec![left];
        borders.extend(gaps.iter().map(|g| (g.0 + g.1) / 2));
        borders.push(right);
        out.push(FoundTable {
            rect: PageRect {
                left,
                top: top - margin.min((top - above) / 2),
                right,
                bottom: bottom + margin.min((below - bottom) / 2),
            },
            borders,
            rows: rows[i..j].iter().map(|r| r.y).collect(),
            unproven: cols.len() == 2
                || cols
                    .iter()
                    .all(|&c| is_wide(c, text) || fill(&rows[i..j], c) >= PROSE_FILL),
        });
    }
    out.sort_by_key(|t| t.rect.top);
    out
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
