# src/utils/logging.py
from rich.console import Console
console = Console()

def info(msg):
    console.log(f"[bold cyan]INFO[/]: {msg}")

def warn(msg):
    console.log(f"[bold yellow]WARN[/]: {msg}")

def error(msg):
    console.log(f"[bold red]ERROR[/]: {msg}")