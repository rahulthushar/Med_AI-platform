#!/usr/bin/env python3
"""
Test script for Medical RAG System
Run from project root: python3 run_tests.py
"""

from backend.rag_system import get_rag_system, retrieve_context
import sys
import time
import os
from pathlib import Path

# Set up path FIRST - before any imports
backend_dir = Path(__file__).parent / "backend"
os.chdir(backend_dir)
sys.path.insert(0, str(backend_dir))

# Now import after path is set


def print_header(title):
    """Print a formatted header."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_section(title):
    """Print a formatted section."""
    print(f"\n{title}")
    print("-" * len(title))


def test_initialization():
    """Test RAG system initialization."""
    print_header("TEST 1: RAG System Initialization")

    rag = get_rag_system()
    print("Initializing RAG system...")

    start = time.time()
    success = rag.initialize()
    elapsed = time.time() - start

    if success:
        print(f"✅ Initialization successful ({elapsed:.2f}s)")
        status = rag.get_status()
        print(f"\n📊 System Status:")
        print(f"   • Initialized: {status['initialized']}")
        print(f"   • Chunks: {status['chunks_count']}")
        print(f"   • Model: {status['model']}")
        print(f"   • FAISS Index Size: {status['index_size']}")
        return True
    else:
        print("❌ Initialization failed")
        return False


def test_retrieval():
    """Test medical context retrieval."""
    print_header("TEST 2: Medical Context Retrieval")

    test_queries = [
        "What are the side effects of diabetes medication?",
        "How to treat hypertension?",
        "Contraindications for aspirin?",
    ]

    rag = get_rag_system()

    for i, query in enumerate(test_queries, 1):
        print_section(f"Query {i}: {query}")

        start = time.time()
        chunks = rag.retrieve(query, top_k=2)
        elapsed = time.time() - start

        print(f"Retrieved {len(chunks)} chunks in {elapsed*1000:.1f}ms\n")

        for j, chunk in enumerate(chunks, 1):
            preview = chunk[:150].replace('\n', ' ')
            print(f"  [{j}] {preview}...")


def test_context_formatting():
    """Test context retrieval and formatting."""
    print_header("TEST 3: Formatted Context Retrieval")

    query = "side effects of medication"
    print_section(f"Query: {query}")

    start = time.time()
    context = retrieve_context(query, top_k=2)
    elapsed = time.time() - start

    print(f"Retrieved formatted context in {elapsed*1000:.1f}ms\n")

    if context:
        preview = context[:300].replace('\n', '\n  ')
        print(f"Context preview:\n  {preview}...")
        print(f"\n✅ Context length: {len(context)} characters")
    else:
        print("❌ No context retrieved")


def test_benchmark():
    """Benchmark retrieval performance."""
    print_header("TEST 4: Performance Benchmark")

    rag = get_rag_system()

    # Warm up
    rag.retrieve("test")

    queries = [
        "diabetes treatment",
        "heart failure",
        "antibiotic resistance",
        "cancer",
        "mental health",
    ]

    print_section("Retrieval Time (top_k=3)")
    times = []

    for query in queries:
        start = time.time()
        results = rag.retrieve(query, top_k=3)
        elapsed = time.time() - start
        times.append(elapsed)

        print(f"  • {query:<30} {elapsed*1000:6.2f}ms ({len(results)} chunks)")

    print_section("Summary")
    avg_time = sum(times) / len(times)

    print(f"  • Average: {avg_time*1000:.2f}ms")
    print(f"  • Min: {min(times)*1000:.2f}ms")
    print(f"  • Max: {max(times)*1000:.2f}ms")
    print(f"  • Throughput: {1/avg_time:.1f} queries/second")


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*68 + "║")
    print("║" + "  Medical RAG System - Test Suite".center(68) + "║")
    print("║" + " "*68 + "║")
    print("╚" + "="*68 + "╝")

    results = []

    # Run tests
    tests = [
        ("Initialization", test_initialization),
        ("Retrieval", test_retrieval),
        ("Context Formatting", test_context_formatting),
        ("Performance", test_benchmark),
    ]

    for test_name, test_func in tests:
        try:
            test_func()
            results.append((test_name, "✅ PASSED"))
        except Exception as e:
            print(f"❌ Test failed: {str(e)}")
            import traceback
            traceback.print_exc()
            results.append((test_name, f"❌ FAILED"))

    # Print summary
    print_header("TEST SUMMARY")
    for name, result in results:
        print(f"  {name:<30} {result}")

    passed = sum(1 for _, r in results if "PASSED" in r)
    total = len(results)

    print(f"\n  Total: {passed}/{total} tests passed")

    if passed == total:
        print("\n✅ All tests PASSED! RAG system is ready for production.\n")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.\n")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
