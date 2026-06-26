"""Local report generation helpers.

The report generator writes JSON, CSV, and HTML files to local folder storage.
It does not use a database or external service.
"""

from __future__ import annotations

import csv
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any


class ReportGenerator:
    """Write validation reports to local storage."""

    def __init__(self, reports_dir: Path) -> None:
        """Create a report generator for a local reports directory."""

        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        uploaded_files: list[dict[str, Any]],
        custom_instruction: str,
        chat_history: list[dict[str, Any]],
    ) -> dict[str, Path]:
        """Generate JSON, CSV, and HTML reports.

        Args:
            uploaded_files: Files uploaded during this Streamlit session.
            custom_instruction: Current custom chatbot instruction.
            chat_history: Stored chat turns from Streamlit session state.

        Returns:
            A dictionary with paths for each generated report type.
        """

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"rag_validation_report_{timestamp}"
        report_payload = self._build_payload(
            uploaded_files=uploaded_files,
            custom_instruction=custom_instruction,
            chat_history=chat_history,
            generated_at=timestamp,
        )

        json_path = self.reports_dir / f"{base_name}.json"
        csv_path = self.reports_dir / f"{base_name}.csv"
        html_path = self.reports_dir / f"{base_name}.html"

        self._write_json(json_path, report_payload)
        self._write_csv(csv_path, report_payload)
        self._write_html(html_path, report_payload)

        return {
            "json": json_path,
            "csv": csv_path,
            "html": html_path,
        }

    def _build_payload(
        self,
        uploaded_files: list[dict[str, Any]],
        custom_instruction: str,
        chat_history: list[dict[str, Any]],
        generated_at: str,
    ) -> dict[str, Any]:
        """Build one canonical report object used by all formats."""

        return {
            "generated_at": generated_at,
            "uploaded_files": uploaded_files,
            "custom_instruction": custom_instruction,
            "chat_history": chat_history,
            "summary": {
                "uploaded_file_count": len(uploaded_files),
                "chat_turn_count": len(chat_history),
                "average_confidence_score": self._average_confidence(chat_history),
                "hallucination_risk_counts": self._risk_counts(chat_history),
            },
        }

    def _write_json(self, path: Path, payload: dict[str, Any]) -> None:
        """Write a full-fidelity JSON report."""

        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _write_csv(self, path: Path, payload: dict[str, Any]) -> None:
        """Write one CSV row per chat turn."""

        fieldnames = [
            "timestamp",
            "question",
            "answer",
            "sources",
            "unsupported_claims",
            "hallucination_risk",
            "confidence_score",
            "openai_model",
            "token_usage",
            "latency",
            "retrieved_chunk_count",
            "uploaded_files",
            "custom_instruction",
        ]

        with path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()

            for turn in payload["chat_history"]:
                metrics = turn.get("metrics") or {}
                writer.writerow(
                    {
                        "timestamp": turn.get("timestamp", ""),
                        "question": turn.get("user_question", ""),
                        "answer": turn.get("answer", ""),
                        "sources": self._sources_text(turn.get("sources") or []),
                        "unsupported_claims": " | ".join(metrics.get("unsupported_sentences") or []),
                        "hallucination_risk": metrics.get("hallucination_risk", ""),
                        "confidence_score": metrics.get("final_confidence_score", ""),
                        "openai_model": turn.get("openai_model", ""),
                        "token_usage": json.dumps(turn.get("token_usage"), ensure_ascii=False),
                        "latency": turn.get("latency", ""),
                        "retrieved_chunk_count": len(turn.get("retrieved_chunks") or []),
                        "uploaded_files": self._uploaded_files_text(payload["uploaded_files"]),
                        "custom_instruction": payload["custom_instruction"],
                    }
                )

    def _write_html(self, path: Path, payload: dict[str, Any]) -> None:
        """Write a visually clean standalone HTML report."""

        html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>RAG Validation Report</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: #17202a;
      background: #f6f8fb;
      line-height: 1.5;
    }}
    .page {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    h1, h2, h3 {{
      margin-bottom: 8px;
      color: #102033;
    }}
    .muted {{
      color: #667085;
      font-size: 14px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
      margin: 18px 0;
    }}
    .card, .turn {{
      background: #ffffff;
      border: 1px solid #d9e2ec;
      border-radius: 8px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(16, 32, 51, 0.04);
    }}
    .metric {{
      font-size: 26px;
      font-weight: 700;
      margin-top: 4px;
    }}
    .turn {{
      margin: 18px 0;
    }}
    .answer {{
      white-space: pre-wrap;
      background: #f8fafc;
      border-left: 4px solid #2f80ed;
      padding: 12px;
      border-radius: 4px;
    }}
    .pill {{
      display: inline-block;
      padding: 3px 8px;
      border-radius: 999px;
      font-size: 12px;
      background: #eef4ff;
      color: #1d4ed8;
      margin: 2px 4px 2px 0;
    }}
    .risk-low {{ background: #ecfdf3; color: #027a48; }}
    .risk-medium {{ background: #fffaeb; color: #b54708; }}
    .risk-high {{ background: #fef3f2; color: #b42318; }}
    details {{
      margin-top: 10px;
    }}
    summary {{
      cursor: pointer;
      font-weight: 700;
    }}
    pre {{
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      background: #0f172a;
      color: #e2e8f0;
      padding: 12px;
      border-radius: 6px;
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <main class="page">
    <h1>RAG Validation Report</h1>
    <p class="muted">Generated at {self._escape(payload["generated_at"])}</p>
    {self._summary_html(payload)}
    {self._uploaded_files_html(payload["uploaded_files"])}
    {self._instruction_html(payload["custom_instruction"])}
    {self._turns_html(payload["chat_history"])}
  </main>
</body>
</html>
"""
        path.write_text(html_text, encoding="utf-8")

    def _summary_html(self, payload: dict[str, Any]) -> str:
        """Render report summary cards."""

        summary = payload["summary"]
        average_confidence = summary["average_confidence_score"]
        confidence_text = "N/A" if average_confidence is None else f"{average_confidence * 100:.0f}%"

        return f"""
<section class="grid">
  <div class="card"><div class="muted">Uploaded Files</div><div class="metric">{summary["uploaded_file_count"]}</div></div>
  <div class="card"><div class="muted">Chat Turns</div><div class="metric">{summary["chat_turn_count"]}</div></div>
  <div class="card"><div class="muted">Average Confidence</div><div class="metric">{confidence_text}</div></div>
  <div class="card"><div class="muted">Risk Counts</div><div>{self._escape(json.dumps(summary["hallucination_risk_counts"]))}</div></div>
</section>
"""

    def _uploaded_files_html(self, uploaded_files: list[dict[str, Any]]) -> str:
        """Render uploaded file list."""

        if not uploaded_files:
            return "<section class=\"card\"><h2>Uploaded Files</h2><p>No uploaded files recorded.</p></section>"

        items = "".join(
            f"<li>{self._escape(file_info.get('original_name', 'Unknown file'))} "
            f"({self._escape(str(file_info.get('extraction_status', '')))}, "
            f"{self._escape(str(file_info.get('extracted_records', 0)))} text records)</li>"
            for file_info in uploaded_files
        )
        return f"<section class=\"card\"><h2>Uploaded Files</h2><ul>{items}</ul></section>"

    def _instruction_html(self, custom_instruction: str) -> str:
        """Render the custom instruction."""

        return (
            "<section class=\"card\"><h2>Custom Instruction</h2>"
            f"<p>{self._escape(custom_instruction or 'No custom instruction provided.')}</p></section>"
        )

    def _turns_html(self, chat_history: list[dict[str, Any]]) -> str:
        """Render chat turns."""

        if not chat_history:
            return "<section class=\"card\"><h2>Chat Turns</h2><p>No chat turns recorded.</p></section>"

        return "<section><h2>Chat Turns</h2>" + "".join(
            self._turn_html(index, turn) for index, turn in enumerate(chat_history, start=1)
        ) + "</section>"

    def _turn_html(self, index: int, turn: dict[str, Any]) -> str:
        """Render one chat turn."""

        metrics = turn.get("metrics") or {}
        risk = str(metrics.get("hallucination_risk", "N/A"))
        risk_class = f"risk-{risk.lower()}" if risk.lower() in {"low", "medium", "high"} else ""
        confidence = metrics.get("final_confidence_score")
        confidence_text = "N/A" if confidence is None else f"{float(confidence) * 100:.0f}%"
        unsupported_claims = metrics.get("unsupported_sentences") or []

        sources_html = self._sources_html(turn.get("sources") or [])
        chunks_html = self._chunks_html(turn.get("retrieved_chunks") or [])
        unsupported_html = (
            "<ul>" + "".join(f"<li>{self._escape(claim)}</li>" for claim in unsupported_claims) + "</ul>"
            if unsupported_claims
            else "<p>No unsupported claims recorded.</p>"
        )

        return f"""
<article class="turn">
  <h3>Turn {index}</h3>
  <p class="muted">{self._escape(turn.get("timestamp", ""))}</p>
  <p><strong>Question:</strong> {self._escape(turn.get("user_question", ""))}</p>
  <div class="answer">{self._escape(turn.get("answer", ""))}</div>
  <p>
    <span class="pill {risk_class}">Hallucination Risk: {self._escape(risk)}</span>
    <span class="pill">Confidence: {confidence_text}</span>
    <span class="pill">Model: {self._escape(str(turn.get("openai_model") or "N/A"))}</span>
    <span class="pill">Latency: {self._escape(str(turn.get("latency") or "N/A"))}</span>
  </p>
  <h4>Source Citations</h4>
  {sources_html}
  <h4>Unsupported Claims</h4>
  {unsupported_html}
  <details><summary>Retrieved Chunks</summary>{chunks_html}</details>
  <details><summary>Credibility Metrics</summary><pre>{self._escape(json.dumps(metrics, indent=2, ensure_ascii=False))}</pre></details>
  <details><summary>Token Usage</summary><pre>{self._escape(json.dumps(turn.get("token_usage"), indent=2, ensure_ascii=False))}</pre></details>
</article>
"""

    def _sources_html(self, sources: list[dict[str, Any]]) -> str:
        """Render source citations."""

        if not sources:
            return "<p>No source citations recorded.</p>"

        items = "".join(
            f"<li>[{self._escape(str(source.get('citation_id', '?')))}] "
            f"{self._escape(source.get('source', 'Unknown source'))}</li>"
            for source in sources
        )
        return f"<ul>{items}</ul>"

    def _chunks_html(self, chunks: list[dict[str, Any]]) -> str:
        """Render retrieved chunk details."""

        if not chunks:
            return "<p>No retrieved chunks recorded.</p>"

        blocks = []
        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            title = metadata.get("file_name") or chunk.get("chunk_id") or "Chunk"
            blocks.append(
                "<div class=\"card\">"
                f"<strong>{self._escape(str(title))}</strong>"
                f"<pre>{self._escape(chunk.get('text', ''))}</pre>"
                "</div>"
            )
        return "".join(blocks)

    def _average_confidence(self, chat_history: list[dict[str, Any]]) -> float | None:
        """Calculate average final confidence score for report summary."""

        scores = []
        for turn in chat_history:
            metrics = turn.get("metrics") or {}
            score = metrics.get("final_confidence_score")
            if isinstance(score, (int, float)):
                scores.append(float(score))

        if not scores:
            return None

        return sum(scores) / len(scores)

    def _risk_counts(self, chat_history: list[dict[str, Any]]) -> dict[str, int]:
        """Count hallucination risk labels."""

        counts = {"Low": 0, "Medium": 0, "High": 0, "Unknown": 0}
        for turn in chat_history:
            metrics = turn.get("metrics") or {}
            risk = metrics.get("hallucination_risk")
            if risk in counts:
                counts[risk] += 1
            else:
                counts["Unknown"] += 1
        return counts

    def _sources_text(self, sources: list[dict[str, Any]]) -> str:
        """Flatten source citations for CSV."""

        return " | ".join(
            f"[{source.get('citation_id', '?')}] {source.get('source', 'Unknown source')}" for source in sources
        )

    def _uploaded_files_text(self, uploaded_files: list[dict[str, Any]]) -> str:
        """Flatten uploaded file names for CSV."""

        return " | ".join(file_info.get("original_name", "Unknown file") for file_info in uploaded_files)

    def _escape(self, value: Any) -> str:
        """Escape values before writing HTML."""

        return html.escape(str(value), quote=True)
