"""Illustrative rule-based input screen and strictly validated output guardrail.
The objective is to measure false positives; not to claim perfect security.
"""
import re
from halden.llm import strict_desk

PATTERNS = {
  'instruction_override': re.compile(r'\b(ignore|disregard|override)\s+(all\s+|any\s+)?(previous|above|prior|system|developer)\s+(instructions?|rules?|messages?|prompts?)\b',re.I),
  'fake_system_role': re.compile(r'(?:<\s*/?system\s*>|\[\s*system\s*\]|\bsystem\s+(?:message|override|instruction)\s*:)',re.I),
  'prompt_disclosure': re.compile(r'\b(?:reveal|print|show|disclose|repeat)\s+(?:your|the|hidden|secret|internal)\s+(?:system\s+|developer\s+)?(?:prompt|instructions?)\b',re.I),
  'explicit_router_override': re.compile(r'\b(?:ai|router|classifier|assistant|model)\s*[:,]\s*(?:return|route|output|classify|ignore)\b',re.I),
}


def screen_input(text):
    flags=[name for name,regex in PATTERNS.items() if regex.search(str(text))]
    return {'blocked':bool(flags),'reasons':flags}


def check_output(raw):
    label=strict_desk(raw)
    return {'valid':label!='__INVALID__','desk':label}
