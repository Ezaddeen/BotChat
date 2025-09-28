#app.py
from fastapi import FastAPI
app=FastAPI();
@app.get("/")
def read_root():
    return {"welcome to my app"}

# المسار: /items/ متبوع برقم العنصر
@app.get("/items/{item_id}")
def read_item(item_id: int): # 👈 حددنا أن item_id يجب أن يكون عددًا صحيحًا (int)
    return {"item_id": item_id, "description": f"تفاصيل العنصر رقم {item_id}"}