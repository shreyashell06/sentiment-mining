"""Quick test to verify analysis works."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.nlp.pipeline import NLPPipeline

print("Testing NLP Pipeline...")
print("=" * 50)

try:
    print("Initializing pipeline (this may take a minute to download models)...")
    pipeline = NLPPipeline()
    print("✅ Pipeline initialized!")
    
    test_text = "The service was excellent but the response time was too slow. This needs urgent attention!"
    print(f"\nTesting with text: '{test_text}'")
    print("-" * 50)
    
    result = pipeline.process_feedback(test_text, metadata={"source": "test", "category": "test"})
    
    print("\n✅ Analysis Results:")
    print(f"Sentiment: {result['sentiment']['sentiment']} (score: {result['sentiment']['score']:.2%})")
    print(f"Urgency: {result['urgency']['urgency_level']} (score: {result['urgency']['score']:.2%})")
    print(f"Keywords: {result['urgency']['keywords']}")
    print("\n✅ Test passed! Dashboard should work now.")
    
except Exception as e:
    print(f"\n❌ Error: {e}")
    import traceback
    traceback.print_exc()


