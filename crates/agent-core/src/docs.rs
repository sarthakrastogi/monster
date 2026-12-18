//! Reading Word (.docx) and PDF files as plain text. They are read-only:
//! the agent can quote and summarise them, and write results to a new
//! Markdown or text file, but never edits the document itself.

use std::io::Read;
use std::path::Path;

use quick_xml::events::Event;

use crate::error::ToolError;

/// Documents are bigger than text files; text is extracted, so this caps
/// the file, not what the model sees.
pub const MAX_DOC_BYTES: u64 = 30 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocKind {
    Word,
    Pdf,
}

impl DocKind {
    pub fn label(self) -> &'static str {
        match self {
            DocKind::Word => "Word document",
            DocKind::Pdf => "PDF",
        }
    }
}

pub fn kind(path: &Path) -> Option<DocKind> {
    match path.extension()?.to_string_lossy().to_lowercase().as_str() {
        "docx" => Some(DocKind::Word),
        "pdf" => Some(DocKind::Pdf),
        _ => None,
    }
}

/// The error for any attempt to change a document.
pub fn read_only_error(shown: &str, k: DocKind) -> ToolError {
    ToolError::new(format!(
        "'{shown}' is a {} and can only be read, not changed. Write the result to a new .md or .txt file instead.",
        k.label()
    ))
}

/// Extract the text of a .docx or .pdf file.
pub fn extract_text(path: &Path, shown: &str, k: DocKind) -> Result<String, ToolError> {
    let size = std::fs::metadata(path)
        .map_err(|_| ToolError::new(format!("'{shown}' does not exist. Use list_dir to see what files there are.")))?
        .len();
    if size > MAX_DOC_BYTES {
        return Err(ToolError::new(format!("'{shown}' is too large to read ({} MB).", size / 1024 / 1024)));
    }
    let bytes = std::fs::read(path).map_err(|e| ToolError::new(format!("Could not read '{shown}': {e}")))?;
    let text = match k {
        DocKind::Word => docx_text(&bytes)
            .map_err(|e| ToolError::new(format!("'{shown}' could not be read as a Word document ({e}).")))?,
        DocKind::Pdf => pdf_text(&bytes).map_err(|e| ToolError::new(format!("'{shown}' could not be read ({e}).")))?,
    };
    let text = tidy(&text);
    if text.trim().is_empty() {
        return Err(ToolError::new(match k {
            DocKind::Pdf => {
                format!("'{shown}' has no text in it; it is probably scanned pages (images), which can't be read here.")
            }
            DocKind::Word => format!("'{shown}' has no text in it."),
        }));
    }
    Ok(text)
}

/// Text of `word/document.xml`: one line per paragraph, `#` for headings,
/// `- ` for list items, and table rows as `cell | cell`.
pub fn docx_text(bytes: &[u8]) -> Result<String, String> {
    let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|_| "not a .docx file".to_string())?;
    let mut xml = String::new();
    zip.by_name("word/document.xml")
        .map_err(|_| "no document.xml inside".to_string())?
        .read_to_string(&mut xml)
        .map_err(|e| e.to_string())?;

    let mut reader = quick_xml::Reader::from_str(&xml);
    let mut out = String::new();
    let mut para = String::new();
    let mut prefix = String::new();
    let mut in_text = false;
    let mut table_depth = 0usize;
    let mut row: Vec<String> = Vec::new();
    loop {
        let ev = reader.read_event().map_err(|e| format!("bad XML: {e}"))?;
        match ev {
            Event::Start(e) | Event::Empty(e) => match e.name().as_ref() {
                "w:t" => in_text = true,
                "w:tab" => para.push('\t'),
                "w:br" | "w:cr" => para.push('\n'),
                "w:tbl" => table_depth += 1,
                "w:pStyle" => {
                    if let Ok(Some(v)) = e.try_get_attribute("w:val") {
                        let style = v.value.to_lowercase();
                        if style == "title" {
                            prefix = "# ".into();
                        } else if let Some(n) = style.strip_prefix("heading").and_then(|n| n.parse::<usize>().ok()) {
                            prefix = format!("{} ", "#".repeat(n.clamp(1, 6)));
                        }
                    }
                }
                "w:numPr" if prefix.is_empty() => prefix = "- ".into(),
                _ => {}
            },
            Event::Text(t) if in_text => para.push_str(&t.xml10_content()),
            Event::GeneralRef(r) if in_text => {
                let s = match r.as_ref() {
                    "amp" => "&".to_string(),
                    "lt" => "<".to_string(),
                    "gt" => ">".to_string(),
                    "quot" => "\"".to_string(),
                    "apos" => "'".to_string(),
                    _ => r.resolve_char_ref().ok().flatten().map(String::from).unwrap_or_default(),
                };
                para.push_str(&s);
            }
            Event::End(e) => match e.name().as_ref() {
                "w:t" => in_text = false,
                "w:p" => {
                    let line = format!("{prefix}{}", para.trim_end());
                    if table_depth > 0 {
                        // Paragraphs inside a cell join with spaces.
                        match row.last_mut() {
                            Some(cell) if !cell.is_empty() => {
                                cell.push(' ');
                                cell.push_str(line.trim());
                            }
                            Some(cell) => cell.push_str(line.trim()),
                            None => row.push(line.trim().to_string()),
                        }
                    } else {
                        out.push_str(&line);
                        out.push('\n');
                    }
                    para.clear();
                    prefix.clear();
                }
                "w:tc" => row.push(String::new()),
                "w:tr" => {
                    // Each cell end pushed an empty slot for the next cell; drop the last.
                    if row.last().is_some_and(|c| c.is_empty()) {
                        row.pop();
                    }
                    out.push_str(&row.join(" | "));
                    out.push('\n');
                    row.clear();
                }
                "w:tbl" => {
                    table_depth = table_depth.saturating_sub(1);
                    out.push('\n');
                }
                _ => {}
            },
            Event::Eof => break,
            _ => {}
        }
    }
    Ok(out)
}

/// PDF text. The PDF parser can panic on unusual files; that becomes an
/// error instead of taking the app down.
pub fn pdf_text(bytes: &[u8]) -> Result<String, String> {
    let bytes = bytes.to_vec();
    match std::panic::catch_unwind(move || pdf_extract::extract_text_from_mem(&bytes)) {
        Ok(Ok(t)) => Ok(t),
        Ok(Err(e)) => Err(format!("not a readable PDF: {e}")),
        Err(_) => Err("the PDF is damaged or uses features that aren't supported".into()),
    }
}

/// Trim line ends and squash runs of blank lines (PDFs produce many).
fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for line in s.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            blank += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank > 0 { "\n\n" } else { "\n" });
        }
        out.push_str(line);
        blank = 0;
    }
    out
}

#[cfg(test)]
pub(crate) mod fixtures {
    use std::io::Write;

    /// A minimal .docx containing `body` (the inside of `<w:body>`).
    pub fn docx(body: &str) -> Vec<u8> {
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>"#
        );
        let mut buf = std::io::Cursor::new(Vec::new());
        let mut z = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        z.start_file("word/document.xml", opts).unwrap();
        z.write_all(xml.as_bytes()).unwrap();
        z.finish().unwrap();
        buf.into_inner()
    }

    /// A minimal one-page PDF showing `lines` in Helvetica.
    pub fn pdf(lines: &[&str]) -> Vec<u8> {
        let mut content = String::from("BT /F1 12 Tf 72 720 Td 14 TL\n");
        for l in lines {
            content.push_str(&format!("({}) Tj T*\n", l.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)")));
        }
        content.push_str("ET");
        let objs = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
            format!("<< /Length {} >>\nstream\n{content}\nendstream", content.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
        ];
        let mut pdf = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.extend_from_slice(format!("{} 0 obj\n{o}\nendobj\n", i + 1).as_bytes());
        }
        let xref = pdf.len();
        pdf.extend_from_slice(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).as_bytes());
        for off in offsets {
            pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        pdf.extend_from_slice(
            format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).as_bytes(),
        );
        pdf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn docx_keeps_structure() {
        let body = r#"
          <w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>Plan</w:t></w:r></w:p>
          <w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr><w:r><w:t>Budget</w:t></w:r></w:p>
          <w:p><w:r><w:t xml:space="preserve">Total is </w:t></w:r><w:r><w:t>40k &amp; rising</w:t></w:r></w:p>
          <w:p><w:pPr><w:numPr><w:ilvl w:val="0"/></w:numPr></w:pPr><w:r><w:t>First item</w:t></w:r></w:p>
          <w:tbl><w:tr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Role</w:t></w:r></w:p></w:tc></w:tr>
                 <w:tr><w:tc><w:p><w:r><w:t>Priya</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Owner</w:t></w:r></w:p></w:tc></w:tr></w:tbl>
          <w:p><w:r><w:t>After</w:t><w:tab/><w:t>tab</w:t></w:r></w:p>"#;
        let t = tidy(&docx_text(&fixtures::docx(body)).unwrap());
        assert_eq!(
            t, "# Plan\n## Budget\nTotal is 40k & rising\n- First item\nName | Role\nPriya | Owner\n\nAfter\ttab",
            "{t}"
        );
        assert!(docx_text(b"not a zip").is_err());
    }

    #[test]
    fn pdf_text_and_bad_pdfs() {
        let t = pdf_text(&fixtures::pdf(&["Quarterly report", "Revenue grew 12% (estimate)"])).unwrap();
        assert!(t.contains("Quarterly report"), "{t:?}");
        assert!(t.contains("Revenue grew 12% (estimate)"), "{t:?}");
        assert!(pdf_text(b"%PDF-1.4 garbage").is_err());
        assert!(pdf_text(b"").is_err());
    }

    #[test]
    fn extract_reports_scans_and_kinds() {
        let d = tempfile::tempdir().unwrap();
        let scan = d.path().join("scan.pdf");
        std::fs::write(&scan, fixtures::pdf(&[])).unwrap();
        let e = extract_text(&scan, "scan.pdf", DocKind::Pdf).unwrap_err();
        assert!(e.message.contains("scanned"), "{}", e.message);
        assert_eq!(kind(Path::new("a/B.DOCX")), Some(DocKind::Word));
        assert_eq!(kind(Path::new("x.pdf")), Some(DocKind::Pdf));
        assert_eq!(kind(Path::new("x.doc")), None, "old .doc files aren't supported");
        assert!(read_only_error("a.pdf", DocKind::Pdf).message.contains("new .md"));
    }
}
