import os
import re
import array
import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from scipy.spatial import KDTree
import trimesh
import threading


class TeethProcessorGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("牙齿模型处理工具")

        # 设置窗口样式
        self.style = ttk.Style()
        self.style.configure('TLabel', font=('Microsoft YaHei UI', 10))
        self.style.configure('TButton', font=('Microsoft YaHei UI', 10))
        self.style.configure('Header.TLabel', font=('Microsoft YaHei UI', 20, 'bold'))

        # 设置窗口大小和位置
        window_width = 800
        window_height = 800
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")

        # 设置最小窗口大小
        self.root.minsize(800, 800)

        # 配置主窗口的网格
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        self.create_widgets()

    def create_widgets(self):
        # 创建主容器
        main_container = ttk.Frame(self.root, padding="20")
        main_container.grid(row=0, column=0, sticky="ew")
        main_container.grid_columnconfigure(0, weight=1)
        main_container.grid_rowconfigure(3, weight=1)  # 让日志区域可以扩展

        # ===== 标题区域 =====
        title_frame = ttk.Frame(main_container)
        title_frame.grid(row=0, column=0, pady=(0, 20), sticky="ew")
        title_frame.grid_columnconfigure(0, weight=1)

        title_label = ttk.Label(title_frame,
                                text="牙齿模型处理工具",
                                style='Header.TLabel')
        title_label.grid(row=0, column=0)

        # ===== 文件选择区域 =====
        file_frame = ttk.LabelFrame(main_container, text="文件选择", padding="10")
        file_frame.grid(row=1, column=0, pady=(0, 20), sticky="ew")
        file_frame.grid_columnconfigure(0, weight=1)

        self.file_path_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_path_var)
        file_entry.grid(row=0, column=0, padx=(5, 10), sticky="ew")

        select_button = ttk.Button(file_frame, text="选择文件", command=self.select_file, width=15)
        select_button.grid(row=0, column=1, padx=5)


        # ===== 进度显示区域 =====
        progress_frame = ttk.Frame(main_container)
        progress_frame.grid(row=2, column=0, pady=(0, 20), sticky="ew")
        progress_frame.grid_columnconfigure(0, weight=1)

        self.progress_var = tk.StringVar(value="准备就绪")
        progress_status = ttk.Label(progress_frame, textvariable=self.progress_var)
        progress_status.grid(row=0, column=0, pady=(0, 5), sticky="w")

        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate')
        self.progress_bar.grid(row=1, column=0, sticky="ew")

        # ===== 日志显示区域 =====
        log_frame = ttk.LabelFrame(main_container, text="处理日志", padding="10")
        log_frame.grid(row=3, column=0, sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(0, weight=0)

        # 创建文本框和滚动条
        log_container = ttk.Frame(log_frame)
        log_container.grid(row=0, column=0, sticky="nsew")
        log_container.grid_columnconfigure(0, weight=1)
        log_container.grid_rowconfigure(0, weight=0)

        self.log_text = tk.Text(log_container,
                                wrap=tk.WORD,
                                font=('Microsoft YaHei UI', 9),
                                background='#F8F8F8',
                                height=15)
        self.log_text.grid(row=0, column=0, sticky="nsew")

        scrollbar = ttk.Scrollbar(log_container,
                                  orient="vertical",
                                  command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=scrollbar.set)

        # ===== 按钮区域 =====
        button_frame = ttk.Frame(main_container)
        button_frame.grid(row=4, column=0, pady=(20, 0), sticky="ew")
        button_frame.grid_columnconfigure(1, weight=1)  # 中间空白区域可扩展

        self.process_button = ttk.Button(button_frame,
                                         text="开始处理",
                                         command=self.start_processing,
                                         width=15)
        self.process_button.grid(row=0, column=0, padx=5)

        quit_button = ttk.Button(button_frame,
                                 text="退出程序",
                                 command=self.root.quit,
                                 width=15)
        quit_button.grid(row=0, column=2, padx=5)

    def log(self, message):
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.root.update()

    def select_file(self):
        file_path = filedialog.askopenfilename(
            title="选择文件",
            filetypes=[
                ("支持的文件格式", "*.obj;*.stl;*.ply"),
                ("OBJ文件", "*.obj"),
                ("STL文件", "*.stl"),
                ("PLY文件", "*.ply"),
                ("所有文件", "*.*")
            ]
        )
        if file_path:
            self.file_path_var.set(file_path)

    def convert_to_obj(self, input_file):
        file_extension = os.path.splitext(input_file)[1].lower()

        if file_extension == '.obj':
            self.log("文件已经是OBJ格式，无需转换")
            return input_file

        output_file = os.path.splitext(input_file)[0] + '.obj'
        try:
            mesh = trimesh.load(input_file)
            mesh.export(output_file)
            self.log(f"文件已转换为OBJ格式：{output_file}")
            return output_file
        except Exception as e:
            self.log(f"格式转换错误：{str(e)}")
            raise

    def load_obj_file(self, file_path, grouped=False):
        vertices = []
        faces = []
        data_string = ""

        with open(file_path, 'r') as file:
            for line in file:
                if grouped and line.startswith("#ZOMPROPERTIES_04"):
                    processed_line = line.replace('#ZOMPROPERTIES_04 ', '').rstrip('\n')
                    data_string += processed_line

                parts = line.strip().split()
                if not parts:
                    continue

                if parts[0] == 'v':
                    x, y, z = map(float, parts[1:4])
                    vertices.append((x, y, z))

                elif parts[0] == 'f':
                    face = []
                    for part in parts[1:]:
                        indices = part.split('/')
                        vertex_index = int(indices[0]) - 1
                        face.append(vertices[vertex_index])
                    faces.append(face)

        return vertices, faces, data_string

    def process_file(self):
        try:
            input_file = self.file_path_var.get()
            if not input_file:
                messagebox.showerror("错误", "请先选择文件")
                return

            self.progress_var.set("正在处理文件...")
            self.progress_bar['value'] = 0

            # 转换格式
            obj_file = self.convert_to_obj(input_file)
            self.progress_bar['value'] = 20

            # 创建Teeth对象
            teeth = Teeth(obj_file, self)
            kdtree = KDTree(teeth.vertices)
            distance = 0.01
            self.progress_bar['value'] = 40

            # 匹配标注文件，格式:以口扫文件名为前缀，包含"_序号"，"_uv"的obj文件
            obj_file_name = os.path.basename(obj_file).split('.')[0]
            pattern = rf"^{re.escape(obj_file_name)}.*?_uv.*?\.obj$"

            directory = os.path.dirname(obj_file)
            files_in_directory = os.listdir(directory)
            uv_files = [file for file in files_in_directory if re.match(pattern, file)]

            total_files = len(uv_files)
            processed_files = 0

            # 开始标注
            for file in uv_files:
                tooth = os.path.join(directory, file)

                if os.path.isfile(tooth):
                    self.log(f"处理文件：{os.path.basename(tooth)}")
                    _, faces, data_string = self.load_obj_file(tooth, True)

                    pattern = r"lb(\d+).*?PolyIDs ints \{([0-9\s]+)\}"
                    matches = re.findall(pattern, data_string)
                    # 提取结果
                    labels = []
                    polyIDs_list = []
                    for label, polyIDs in matches:
                        labels.append(int(label))  # 将提取的lb数字转换为整数
                        polyIDs_list.append(list(map(int, polyIDs.split())))  # 将polyIDs部分转换为整数列表

                    for i in range(len(labels)):
                        if i >= len(polyIDs_list):
                            self.log(f"lb标签的数量与牙齿分组数量不一致，请检查标注")
                            break
                        teeth.number += 1
                        for polyID in polyIDs_list[i]:
                            vertices = faces[polyID]
                            for vertex in vertices:
                                indices = kdtree.query_ball_point(vertex, distance)
                                for i2 in indices:
                                    teeth.labels[i2] = labels[i]
                                    teeth.instances[i2] = teeth.number
                        self.log(f"{os.path.basename(tooth)}标注完成\n")

                    else:
                        self.log(f"{os.path.basename(tooth)}标注失败，请查看Group操作是否正确、lb命名是否正确\n")

                    processed_files += 1
                    progress = 40 + (processed_files / total_files * 40)
                    self.progress_bar['value'] = progress
                else:
                    self.log(f"{tooth}文件错误，请检查命名是否规范。")

            # json格式
            json_data = {
                "id_patient": obj_file_name.split('_')[0],
                "jaw": obj_file_name.split('_')[1],
                "labels": teeth.labels.tolist(),
                "instances": teeth.instances.tolist()
            }

            # 生成json文件
            json_file_path = obj_file.rsplit('.')[0] + ".json"
            with open(json_file_path, 'w') as json_file:
                json_file.write(json.dumps(json_data))

            self.progress_bar['value'] = 100
            self.progress_var.set("处理完成")
            self.log(f"标注文件已保存：{json_file_path}")
            messagebox.showinfo("成功", "文件处理完成！")

        except Exception as e:
            self.progress_var.set("处理出错")
            self.log(f"错误：{str(e)}")
            messagebox.showerror("错误", f"处理过程中发生错误：{str(e)}")

        finally:
            self.process_button['state'] = 'normal'

    def start_processing(self):
        self.process_button['state'] = 'disabled'
        self.log_text.delete(1.0, tk.END)
        threading.Thread(target=self.process_file, daemon=True).start()

    def run(self):
        self.root.mainloop()


class Teeth:
    def __init__(self, path, gui):
        self.vertices, _, _ = gui.load_obj_file(path)
        self.labels = array.array('i', [0] * len(self.vertices))
        self.instances = array.array('i', [0] * len(self.vertices))
        self.number = 0


if __name__ == "__main__":
    app = TeethProcessorGUI()
    app.run()
