"""
Manual test for ActionTranslator (no dependencies required)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Simple test without numpy dependency
print("=" * 60)
print("Manual Test for ActionTranslator")
print("=" * 60)

try:
    from steve1.multiplayer.action_translator import ActionTranslator
    print("✅ ActionTranslator imported successfully")
except Exception as e:
    print(f"❌ Failed to import ActionTranslator: {e}")
    sys.exit(1)

try:
    from steve1.multiplayer.bridge import MinecraftBridge
    print("✅ MinecraftBridge imported successfully")
except Exception as e:
    print(f"❌ Failed to import MinecraftBridge: {e}")
    sys.exit(1)

# Test 1: Create translator
print("\n[Test 1] Creating ActionTranslator...")
translator = ActionTranslator(tick_duration_ms=50)
print("✅ Translator created")

# Test 2: Simple movement action
print("\n[Test 2] Testing simple movement...")
action = {'forward': 1, 'jump': 1}
result = translator.translate(action)
assert result['forward'] == 1, "Forward should be 1"
assert result['jump'] == 1, "Jump should be 1"
assert result['duration'] == 50, "Duration should be 50ms"
print(f"✅ Movement translated: {result}")

# Test 3: Hotbar conversion
print("\n[Test 3] Testing hotbar conversion...")
action = {'hotbar.3': 1}
result = translator.translate(action)
assert result['hotbar'] == 2, "Hotbar 3 should map to index 2"
print(f"✅ Hotbar converted: slot 3 → index {result['hotbar']}")

# Test 4: Empty action
print("\n[Test 4] Testing empty action...")
action = {}
result = translator.translate(action)
assert result['forward'] == 0, "Default forward should be 0"
assert result['camera'] == [0.0, 0.0], "Default camera should be [0, 0]"
print(f"✅ Empty action returns defaults")

# Test 5: Bridge initialization
print("\n[Test 5] Testing bridge initialization...")
bridge = MinecraftBridge(host='localhost', port=3000)
print(f"✅ Bridge initialized: {bridge.host}:{bridge.port}")

# Test 6: Context manager
print("\n[Test 6] Testing context manager...")
try:
    with MinecraftBridge() as b:
        assert b is not None, "Bridge should be created"
    print("✅ Context manager works")
except Exception as e:
    print(f"⚠️  Context manager test (expected to fail without server): {e}")

print("\n" + "=" * 60)
print("✅ All basic tests passed!")
print("=" * 60)
print("\nNote: Full unit tests require numpy.")
print("Install in conda env: conda activate steve1 && python -m unittest tests.test_action_translator")
