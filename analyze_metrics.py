import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analyze_ai_metrics(csv_path: str = "ai_engine_metrics.csv"):
    """Analyze your AI Engine performance from CSV."""
    
    # Check if file exists
    if not Path(csv_path).exists():
        print(f"❌ No metrics file found: {csv_path}")
        print("Run your tutor first to generate data!")
        return
    
    df = pd.read_csv(csv_path)
    print("📊 AI ENGINE PERFORMANCE REPORT")
    print("=" * 50)
    print(f"Total requests analyzed: {len(df)}")
    print()
    
    # 1. Latency Analysis
    print("⏱️  LATENCY STATS")
    latency_stats = df["ai_latency_s"].describe()
    print(f"Average AI time:    {latency_stats['mean']:.3f}s")
    print(f"Fastest:            {latency_stats['min']:.3f}s") 
    print(f"Slowest:            {latency_stats['max']:.3f}s")
    print(f"95th percentile:    {df['ai_latency_s'].quantile(0.95):.3f}s")
    print()
    
    # 2. Reliability
    print("🛡️  RELIABILITY")
    error_rate = df['fallback_used'].mean()
    print(f"Fallback rate:      {error_rate:.1%} ({error_rate*len(df):.0f}/{len(df)})")
    print(f"Success rate:       {(1-error_rate):.1%}")
    print()
    
    # 3. Token Usage (Cost Indicator)
    print("💰 TOKEN USAGE")
    print(f"Avg input tokens:   {df['input_tokens'].mean():.0f}")
    print(f"Avg output tokens:  {df['output_tokens'].mean():.0f}")
    print(f"Avg total tokens:   {df['input_tokens'].sum() + df['output_tokens'].sum():,.0f}")
    print()
    
    # 4. Tutor vs Quiz Performance
    if 'kind' in df.columns:
        print("📈 BY WORKFLOW")
        tutor_df = df[df['kind'] == 'tutor']
        print(f"Tutor avg AI time:  {tutor_df['ai_latency_s'].mean():.3f}s ({len(tutor_df)} requests)")
    
    # 5. Visualizations (Optional)
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Latency histogram
    axes[0,0].hist(df['ai_latency_s'], bins=20, alpha=0.7)
    axes[0,0].set_title('AI Latency Distribution')
    axes[0,0].set_xlabel('Seconds')
    
    # Token usage scatter
    axes[0,1].scatter(df['input_tokens'], df['output_tokens'], alpha=0.6)
    axes[0,1].set_xlabel('Input Tokens')
    axes[0,1].set_ylabel('Output Tokens')
    axes[0,1].set_title('Tokens: Input vs Output')
    
    # Reliability pie
    axes[1,0].pie([1-df['fallback_used'].mean(), df['fallback_used'].mean()],
                  labels=['Success', 'Fallback'], autopct='%1.1f%%')
    axes[1,0].set_title('Reliability')
    
    # Latency boxplot by kind
    if 'kind' in df.columns:
        df.boxplot(column='ai_latency_s', by='kind', ax=axes[1,1])
    
    plt.tight_layout()
    plt.savefig('ai_performance_charts.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("📈 Charts saved to: ai_performance_charts.png")
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    analyze_ai_metrics()
