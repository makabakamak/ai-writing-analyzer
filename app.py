from flask import Flask, render_template, request
from analysis import structure_analysis, modal_analysis, diversity_analysis

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    text = request.form['text']
    if not text.strip():
        return render_template('index.html', error="请输入文本内容")
    
    structure = structure_analysis(text)
    modal = modal_analysis(text)
    diversity = diversity_analysis(text)
    
    return render_template(
        'result.html',
        structure=structure,
        modal=modal,
        diversity=diversity,
        original_text=text[:100] + "..." if len(text) > 100 else text
    )

if __name__ == '__main__':
    app.run(debug=True)