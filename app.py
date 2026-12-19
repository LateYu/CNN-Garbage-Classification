"""Gradio 本地网页：上传图片识别，并查看实验结果。"""
import gradio as gr
from config import MODEL_PATH, OUTPUT_DIR
from predict import load_model, predict_image


def main():
    # 启动时只加载一次模型，避免每次预测重复加载
    model = None
    if MODEL_PATH.exists():
        model = load_model()

    def classify(image):
        # 点击识别按钮时执行此函数
        if image is None:
            raise gr.Error('请先上传图片')
        if model is None:
            raise gr.Error('请先运行 train.py，再重启界面')
        scores = predict_image(model, image)
        best_class = max(scores, key=scores.get)
        return scores, best_class

    # Blocks 用于组织页面，Tab 用于切换功能
    with gr.Blocks(title='智能垃圾分类系统') as demo:
        gr.Markdown('# 基于 CNN 的智能垃圾分类系统\nTrashNet 六分类 · PyTorch\n\n仅识别单件垃圾材质类别，不等同于当地投放规则。')
        with gr.Tab('图片识别'):
            with gr.Row():
                image = gr.Image(type='pil', label='上传垃圾图片')
                with gr.Column():
                    result = gr.Label(num_top_classes=6, label='模型置信度')
                    category = gr.Textbox(label='预测类别', interactive=False)
            button = gr.Button('开始识别', variant='primary')
            # 将输入图片传给 classify，返回值对应两个输出组件
            button.click(fn=classify, inputs=image, outputs=[result, category])
            gr.Markdown('置信度不是实际正确率；未知物体也可能被强制归入六类之一。')
        with gr.Tab('实验结果'):
            for name in ['loss.png', 'accuracy.png', 'confusion_matrix.png']:
                path = OUTPUT_DIR / name
                if path.exists():
                    gr.Image(value=str(path), label=name, interactive=False)
            report_path = OUTPUT_DIR / 'test_report.txt'
            if report_path.exists():
                report = report_path.read_text(encoding='utf-8')
            else:
                report = '请先运行 test.py，再重启界面'
            gr.Textbox(value=report, label='测试报告', lines=16, interactive=False)
    # 仅本机访问，不生成公网分享链接
    demo.launch(server_name='127.0.0.1', share=False)


if __name__ == '__main__':
    main()
