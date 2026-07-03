import argparse
from typing import Any

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.table import Table


console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="Terminal chat client for the RAG API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/query", help="Query endpoint URL.")
    parser.add_argument("--top-k", type=int, default=6, help="Number of final reranked sources to use.")
    args = parser.parse_args()

    console.print("[bold]Enterprise Hybrid RAG Chat[/bold]")
    console.print("Ask a question, or type 'exit' to quit.\n")

    while True:
        question = console.input("[bold cyan]Question> [/bold cyan]").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue

        try:
            response = httpx.post(args.url, json={"question": question, "top_k": args.top_k}, timeout=120)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            console.print(f"[red]API error:[/red] {exc.response.status_code} {exc.response.text}")
            continue
        except httpx.HTTPError as exc:
            console.print(f"[red]Request failed:[/red] {exc}")
            continue

        render_response(response.json())


def render_response(payload: dict[str, Any]) -> None:
    console.print(Panel(payload.get("answer", ""), title="Answer", border_style="green"))

    citations = payload.get("citations") or []
    if citations:
        table = Table(title="Sources")
        table.add_column("ID")
        table.add_column("Document")
        table.add_column("Page")
        table.add_column("Section")
        for citation in citations:
            table.add_row(
                str(citation.get("source_id", "")),
                str(citation.get("source_document", "")),
                str(citation.get("page_number", "")),
                str(citation.get("section") or "Unknown"),
            )
        console.print(table)

    verification = payload.get("verification") or {}
    if verification:
        score = verification.get("integrity_score", 0.0)
        console.print(f"[bold]Citation integrity:[/bold] {score:.0%}")
        for claim in verification.get("claims", []):
            status = "[green]supported[/green]" if claim.get("supported") else "[red]not supported[/red]"
            console.print(f"- {status}: {claim.get('claim', '')} ({claim.get('source_id', '')})")

    latency = payload.get("latency_ms") or {}
    if latency:
        console.print(f"[dim]Latency: {latency}[/dim]")


if __name__ == "__main__":
    main()
