"""Build the analysis file data/daily_wide_1981_2024.csv.gz from the Earth Engine exports in data/raw/."""
import glob, os, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); root = os.path.dirname(here)
df = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(root, 'data', 'raw', 'daily_*.csv.gz'))))
df = df.drop_duplicates(['site', 'date', 'product'])
W = df.pivot_table(index=['site', 'date'], columns='product', values='rain_mm').reset_index()
W.to_csv(os.path.join(root, 'data', 'daily_wide_1981_2024.csv.gz'), index=False, float_format='%.4f')
print(W.shape)
