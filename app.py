import os
import uuid
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse

# 导入你封装好的两个模块
from sam3process.sam_processor import SAM3MaskGenerator
from sam3process.mask2geojson import Mask2GeoJSON

# ====================== FastAPI 应用 ======================
app = FastAPI(title="风机检测API", description="输入卫星TIF → 输出风机经纬度GeoJSON")

# 全局初始化（模型只加载一次，超快）
sam_generator = SAM3MaskGenerator()
mask2geojson = Mask2GeoJSON()

# 临时文件夹（自动保存上传的 tif）
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ====================== 核心接口 ======================
@app.post("/detect_wind_turbine")
async def detect(file: UploadFile = File(...)):
    try:
        # 1. 生成唯一文件名
        file_id = str(uuid.uuid4())
        tif_path = os.path.join(UPLOAD_FOLDER, f"{file_id}.tif")

        # 2. 保存上传的 tif
        with open(tif_path, "wb") as f:
            f.write(await file.read())

        # 3. 调用 SAM3 → 生成 mask（自动存在同目录）
        print("正在生成 mask...")
        mask_path = sam_generator.generate_mask(tif_path)

        # 4. 调用 mask2geojson → 生成 GeoJSON（带经纬度）
        geojson_path = os.path.join(UPLOAD_FOLDER, f"{file_id}.geojson")
        turbines = mask2geojson.convert(tif_path, geojson_path)

        # 5. 返回结果
        return JSONResponse(content={
            "code": 200,
            "msg": "成功",
            "count": len(turbines),
            "wind_turbines": turbines,
            "input_tif": tif_path,
            "mask_tif": mask_path,
            "geojson": geojson_path
        })

    except Exception as e:
        return JSONResponse(content={"code": 500, "msg": f"失败：{str(e)}"}, status_code=500)

# ====================== 启动 ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)