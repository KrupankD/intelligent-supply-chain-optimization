from pathlib import Path
import numpy as np
import pandas as pd
rng = np.random.default_rng(42)
rows = []
for store in range(1,4):
    for item in range(1,6):
        for i,date in enumerate(pd.date_range('2023-01-01', periods=500)):
            sales = rng.poisson(max(1, 12+item*4+store+5*np.sin(i*2*np.pi/7)+i*.02))
            rows.append((date,store,item,sales))
Path('data').mkdir(exist_ok=True)
pd.DataFrame(rows,columns=['date','store','item','sales']).to_csv('data/demo.csv',index=False)
