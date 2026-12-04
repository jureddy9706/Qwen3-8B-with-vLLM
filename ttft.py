"""Measure time to first visible content and approximate chunk throughput."""
import time

from openai import OpenAI

MODEL = "Qwen/Qwen3-8B"
PROMPT = "Write a 200-word explanation of how a car engine works. /no_think"


def measure_stream(client):
    start = time.perf_counter()
    first_content = None
    content_chunks = 0
    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT}],
        max_tokens=300,
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            if first_content is None:
                first_content = time.perf_counter()
            content_chunks += 1
    end = time.perf_counter()
    if first_content is None:
        return None, 0.0, end - start
    # Chunks are not necessarily tokens; this is only an approximate rate.
    rate = content_chunks / (end - first_content) if end > first_content else 0.0
    return (first_content - start) * 1000, rate, end - start


def main():
    client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
    for index in range(1, 6):
        ttft, rate, duration = measure_stream(client)
        if ttft is None:
            print(f"run {index}: no visible content, total {duration:.2f} s")
        else:
            print(f"run {index}: TTFT {ttft:.0f} ms, "
                  f"~{rate:.1f} content chunks/s, total {duration:.2f} s")


if __name__ == "__main__":
    main()
