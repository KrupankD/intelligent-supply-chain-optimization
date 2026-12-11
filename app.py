from pathlib import Path
import joblib
import streamlit as st
import plotly.graph_objects as go
from core import forecast,inventory
st.set_page_config(page_title='Supply Chain Intelligence',layout='wide')
st.title('Supply Chain Intelligence')
@st.cache_resource
def get_bundle():
    path=Path('models/bundle.joblib')
    if not path.exists():
        import subprocess,sys
        subprocess.run([sys.executable,'demo.py'],check=True)
        subprocess.run([sys.executable,'train.py'],check=True)
    return joblib.load(path)
b=get_bundle(); d=b['history']; st.caption('Model: '+b['name']+' | Inventory inputs are scenario assumptions. Sales proxy demand.')
store=st.sidebar.selectbox('Store',sorted(d.store.unique())); sub=d[d.store==store]; item=st.sidebar.selectbox('Item',sorted(sub.item.unique())); h=sub[sub.item==item]
lead=st.sidebar.slider('Lead time (days)',1,30,7); review=st.sidebar.slider('Additional coverage (days)',1,30,7)
stock=st.sidebar.number_input('On-hand units',min_value=0,value=100); inbound=st.sidebar.number_input('Inbound units',min_value=0,value=0); back=st.sidebar.number_input('Backorders',min_value=0,value=0)
z=st.sidebar.selectbox('Target service level (approximate)',[1.28,1.645,2.326],index=1,format_func=lambda x:{1.28:'90%',1.645:'95%',2.326:'99%'}[x])
f=forecast(b['model'],h,lead+review); r=inventory(f.forecast.tolist(),h.sales.tail(90).std(),lead,review,stock,inbound,back,z)
cols=st.columns(3); cols[0].metric('Forecast demand',round(f.forecast.sum())); cols[1].metric('Reorder point',r['reorder_point']); cols[2].metric('Suggested order',r['order_quantity'])
st.write(r); fig=go.Figure(); fig.add_scatter(x=h.date.tail(90),y=h.sales.tail(90),name='Historical sales'); fig.add_scatter(x=f.date,y=f.forecast,name='Forecast'); st.plotly_chart(fig,use_container_width=True)
st.subheader('Model evaluation: rolling one-day predictions'); st.dataframe(b['metrics']); st.caption('Recursive multi-day forecast accuracy is not measured by these one-day scores. Safety stock assumes independent daily demand and fixed lead time.')
st.download_button('Download forecast CSV',f.to_csv(index=False),'forecast.csv','text/csv')
