from pathlib import Path
from streamlit.testing.v1 import AppTest
app=AppTest.from_file(str(Path(__file__).with_name('app.py')),default_timeout=120)
app.run()
assert not app.exception, app.exception
app.button[0].click().run()
assert not app.exception and len(app.metric)>0, app.exception
print('Streamlit OK')
