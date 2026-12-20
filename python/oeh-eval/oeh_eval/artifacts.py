"""Experiment outputs live outside the checkout. Source contains only definitions and reports."""
import os
from pathlib import Path


def results_root(repo=None):
    repo=Path(repo) if repo else Path(__file__).resolve().parents[3]
    value=os.environ.get('OEH_RESULTS_ROOT')
    pointer=repo/'.oeh-results-root'
    if not value and pointer.is_file():value=pointer.read_text(encoding="utf-8").strip()
    root=Path(value).expanduser().resolve() if value else Path.home()/'.local/share/oeh/results'
    if root==repo.resolve() or root.is_relative_to(repo.resolve()):raise ValueError('OEH_RESULTS_ROOT must be outside the source checkout')
    return root


def artifact_path(path,repo=None):
    """Resolve pre-migration source-relative paths without adding a symlink to the repo."""
    repo=Path(repo) if repo else Path(__file__).resolve().parents[3];p=Path(path)
    if not p.is_absolute():p=repo/p
    try:rel=p.relative_to(repo)
    except ValueError:
        if 'benchmark-results' in p.parts:return results_root(repo)/'raw'/Path(*p.parts[p.parts.index('benchmark-results')+1:])
        return p
    if rel.parts and rel.parts[0]=='benchmark-results':return results_root(repo)/'raw'/Path(*rel.parts[1:])
    if rel.parts and rel.parts[0]=='experiments' and ('data' in rel.parts or 'figures' in rel.parts):return results_root(repo)/'historical'/rel
    return p
