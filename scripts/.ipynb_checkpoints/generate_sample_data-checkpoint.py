import pandas as pd
import numpy as np

np.random.seed(42)
n = 500000
df = pd.DataFrame({
    'user_id': [f'u_{i:06d}' for i in np.random.randint(0, 10000, n)],
    'timestamp': np.sort(np.random.randint(1717200000000, 1717286400000, n)),
    'page_url': np.random.choice(['/home', '/search', '/product/123', '/cart', '/checkout'], n, p=[0.3, 0.25, 0.3, 0.1, 0.05]),
    'dwell_time_ms': np.random.exponential(30000, n).astype(int),
    'referral_source': np.random.choice(['organic', 'paid', 'direct'], n)
})
df.to_parquet('data/clickstream_raw.parquet', index=False)