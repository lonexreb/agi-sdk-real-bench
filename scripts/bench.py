import asyncio
from dotenv import load_dotenv

load_dotenv()

from agi_agents.shubh_agent import ShubhAgent
from arena import RunHarness


async def main():
    agent = ShubhAgent()

    # Run all 16 hackathon tasks
    tasks = [
        "src/benchmarks/hackathon/tasks/gocalendar-1.json",
        # "src/benchmarks/hackathon/tasks/gocalendar-2.json",
        # "src/benchmarks/hackathon/tasks/gocalendar-9.json",
        # "src/benchmarks/hackathon/tasks/gocalendar-10.json",
        # "src/benchmarks/hackathon/tasks/gomail-1.json",
        # "src/benchmarks/hackathon/tasks/gomail-5.json",
        # "src/benchmarks/hackathon/tasks/gomail-6.json",
        # "src/benchmarks/hackathon/tasks/gomail-7.json",
        # "src/benchmarks/hackathon/tasks/networkin-1.json",
        # "src/benchmarks/hackathon/tasks/networkin-8.json",
        # "src/benchmarks/hackathon/tasks/networkin-13.json",
        # "src/benchmarks/hackathon/tasks/networkin-15.json",
        # "src/benchmarks/hackathon/tasks/marrisuite-1.json",
        # "src/benchmarks/hackathon/tasks/marrisuite-4.json",
        # "src/benchmarks/hackathon/tasks/marrisuite-5.json",
        # "src/benchmarks/hackathon/tasks/marrisuite-10.json",
    ]

    harness = RunHarness(
        agent=agent,
        tasks=tasks,
        parallel=1,  # Sequential to avoid rate limits
        sample_count=1,
        max_steps=20,  # Increased for complex tasks
        headless=True,
    )

    results = await harness.run()
    print("\n" + "="*60)
    print("BENCHMARK RESULTS")
    print("="*60)
    print(results)


if __name__ == "__main__":
    asyncio.run(main())
