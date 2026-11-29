import os
import shutil
import pandas as pd

source_repo = r"C:\Users\Admin\.gemini\antigravity\scratch\CAFA-TTA"
desktops = [r"C:\Users\Admin\OneDrive\Desktop", r"C:\Users\Admin\Desktop"]

for dt in desktops:
    if os.path.exists(dt):
        target_dir = os.path.join(dt, "CAFA-TTA_Ket_Qua_Bao_Cao")
        os.makedirs(target_dir, exist_ok=True)
        
        # 1. summary.csv
        csv_src = os.path.join(source_repo, "experiments", "upgrade_audit", "summary.csv")
        if os.path.exists(csv_src):
            shutil.copy2(csv_src, os.path.join(target_dir, "summary_so_lieu_goc.csv"))
            
            # Create HTML viewer
            df = pd.read_csv(csv_src)
            html_table = df.to_html(index=False, classes="table-data")
            html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Bảng Số Liệu Benchmark CAFA-TTA</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 30px; background: #f8fafc; color: #1e293b; }}
        h1 {{ color: #1e3a8a; border-bottom: 3px solid #3b82f6; padding-bottom: 10px; }}
        p {{ font-size: 15px; color: #475569; }}
        table {{ border-collapse: collapse; width: 100%; background: white; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); border-radius: 8px; margin-top: 20px; }}
        th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; font-size: 13px; }}
        th {{ background: #1e293b; color: #ffffff; font-weight: 600; text-transform: uppercase; font-size: 12px; position: sticky; top: 0; }}
        tr:hover {{ background: #f1f5f9; }}
    </style>
</head>
<body>
    <h1>Bảng Số Liệu Benchmark CAFA-TTA (Audited Official Results)</h1>
    <p>Tổng hợp 60 thực nghiệm trên 6 kịch bản miền (Clean, Stain, Noise, Blur, Mixed, Severities) đối chiếu Source-only, Tent, EATA, SAR và các biến thể CAFA-TTA.</p>
    {html_table}
</body>
</html>"""
            with open(os.path.join(target_dir, "BANG_SO_LIEU_XEM_NHANH.html"), "w", encoding="utf-8") as f:
                f.write(html_content)

        # 2. UPGRADE_RESULTS.md
        doc_src = os.path.join(source_repo, "docs", "UPGRADE_RESULTS.md")
        if os.path.exists(doc_src):
            shutil.copy2(doc_src, os.path.join(target_dir, "UPGRADE_RESULTS_Bao_Cao_Chi_Tiet.md"))

        # 3. Figures
        fig_src = os.path.join(source_repo, "experiments", "research_outputs", "figures")
        if os.path.exists(fig_src):
            fig_dst = os.path.join(target_dir, "26_Bieu_Do_Nghien_Cuu")
            if os.path.exists(fig_dst):
                shutil.rmtree(fig_dst)
            shutil.copytree(fig_src, fig_dst)

        print(f"Hoàn thành thư mục: {target_dir}")
