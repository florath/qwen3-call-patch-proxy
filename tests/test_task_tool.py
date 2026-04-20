#!/usr/bin/env python3
"""
Test that Task tool name inference and fixes work
"""
import os
import sys

from qwen3_call_patch_proxy import (CONFIG_FILE, ToolFixEngine,
                                    infer_tool_name_from_content)

sys.path.insert(0, os.path.dirname(__file__))


def test_task_tool_inference():
    """Test Task tool inference"""
    test_cases = [
        # Task tool with all required parameters
        ('{"description": "Research Game of Life rules", "prompt": "Research Conway\'s Game of Life rules and requirements for implementation", "subagent_type": "general"}', "task"),
        # Task tool missing subagent_type (should be inferred but might not have fixes)
        # Won't be inferred without subagent_type
        ('{"description": "Search for files", "prompt": "Find all Python files"}', ""),
    ]

    print("Testing Task tool name inference:")
    for content, expected in test_cases:
        result = infer_tool_name_from_content(content)
        print(f"  {content[:50]}... -> {result}")
        assert result == expected, f"Expected '{expected}', got '{result}'"

    print(
        f"Task tool inference tests: {len(test_cases)}/{len(test_cases)} passed")


def test_task_tool_fixes():
    """Test Task tool fixes"""
    print("\nTesting Task tool fixes:")

    # Create fix engine
    engine = ToolFixEngine(CONFIG_FILE)

    # Test case: missing subagent_type
    args_input = {
        "description": "Research something",
        "prompt": "Research this topic"
    }

    print(f"  Input: {args_input}")

    # Apply fixes
    _, fixed_args = engine.apply_fixes("task", args_input.copy(), "test-task")

    print(f"  Output: {fixed_args}")

    assert "subagent_type" in fixed_args and fixed_args["subagent_type"] == "general-purpose", \
        f"Default subagent_type not added correctly: {fixed_args}"
    print("  ✓ Default subagent_type added successfully")


if __name__ == "__main__":
    test_task_tool_inference()
    test_task_tool_fixes()

    print("\n🎉 All Task tool tests passed!")
    sys.exit(0)
