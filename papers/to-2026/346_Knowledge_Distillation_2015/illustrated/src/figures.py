"""Knowledge Distillation · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ["00-cover", "01-temperature", "02-training", "03-gradient", "04-mnist", "05-speech", "06-specialists", "07-transfer"]
WHITE = '#FFFFFF'
LIGHT = {BLUE: BLUE_LL, GREEN: GREEN_LL, ORANGE: ORANGE_LL, MUTED: PANEL, INK: WHITE}
P = []


def add(*items):
    P.extend(items)


def begin(i, topic, title, sub):
    add(header(title, sub, i, f'{i:02d}  ·  {topic}'))


def node(x, y, w, h, s, col=BLUE, size=16, sub=None):
    return box(x, y, w, h, s, size, LIGHT[col], col, 1.5, 8,
               color=col, weight=700, sub=sub, sub_size=13)


def note(x, y, w, s, col=BLUE, h=48, size=15):
    return box(x, y, w, h, s, size, LIGHT[col], mix(WHITE, col, .19),
               1, 7, color=INK, weight=500)


def table(x, y, widths, rows, rh=38, size=15, highlight=-1):
    for i, row in enumerate(rows):
        yy = y + i * rh
        if i in (0, highlight):
            add(rect(x, yy, sum(widths), rh, PANEL2 if not i else BLUE_LL, 'none', 0, 3))
        else:
            add(line(x, yy+rh, x+sum(widths), yy+rh, LINE, .8))
        for j, (w, val) in enumerate(zip(widths, row)):
            xx = x + sum(widths[:j])
            col = BLUE if i == highlight else MUTED if i == 0 else INK
            add(ctext(xx + (10 if j == 0 else w/2), yy+rh/2, str(val), size-1 if not i else size,
                      anchor='start' if not j else 'middle', fill=col,
                      weight=700 if i in (0, highlight) or not j else 500))


def panel(x,y,w,h,title,sub=''):
    add(rect(x,y,w,h,WHITE,LINE,1.4,12),text(x+24,y+39,title,21,INK,700))
    if sub:
        add(text(x+24,y+73,sub,17,MUTED))


def takeaway(y, items, bottom=842):
    w=(1480-18*(len(items)-1))/len(items)
    for i,(head,main,desc) in enumerate(items):
        x=60+i*(w+18)
        col=[BLUE,GREEN,ORANGE,BLUE][i]
        add(rect(x,y,w,bottom-y,PANEL,LINE,1.3,10),rect(x,y,5,bottom-y,col,'none',0,2),
            text(x+22,y+37,head,18,col,700),text(x+22,y+87,main,23,INK,700),
            text(x+22,y+128,desc,17,MUTED,lh=1.65))


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import knowledge_distillation_minimal as demo


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


COLORS = [BLUE, GREEN, ORANGE]


def two(x, y, angular=False):
    """Two distinct handwritten twos, drawn in 144 by 154 model coordinates."""
    d = ('M12 30 L114 15 Q135 14 116 40 L17 133 Q72 124 130 134'
         if angular else
         'M15 44 C26 -5 126 2 114 52 C108 78 53 96 18 133 Q70 115 129 135')
    return (rect(x,y,144,154,PANEL,LINE,1.4,12) +
            f'<g transform="translate({x} {y})">'+path(d,INK,11)+'</g>')


def cover():
    add(text(60,82,'论文方法图解  ·  共 8 张',18,MUTED,700),
        text(60,152,'Knowledge Distillation',51,INK,800),
        text(60,205,'Distilling the Knowledge in a Neural Network',27,INK,700),
        text(60,268,'写的都是 2，老师还想告诉学生什么？',26,INK,700),
        text(60,315,'Hinton、Vinyals、Dean  ·  Google  ·  arXiv 2015',18,MUTED),
        rect(60,350,685,186,PANEL,LINE,1.4,12),text(84,390,'一句话',18,INK,700),
        text(84,434,['一个 2 的第二选择是 3，另一个 2 的第二选择是 7。','把教师对各个答案的判断一起交给学生，小模型就有机会','学到真实标签没有写出来的区别。'],21,INK,500,lh=1.65),
        text(60,581,'目录',18,MUTED,700))
    for i,s in enumerate(['温度与次选概率','两条训练信号','梯度和高温极限','删掉数字 3 的实验','语音识别与过拟合','通才与专才怎样合作','两点蒸馏实验']):
        add(text(60+342*(i%2),619+34*(i//2),f'{i+1:02d}   {s}',18,INK,500))
    panel(773,60,767,662,'两张手写图，同一个正确答案','三分类教学示意。固定温度 T = 2，手写图与分数均为构造。')
    for j,scores in enumerate((demo.V,demo.Z)):
        y=187+262*j
        add(two(816,y,j),ctext(888,y+193,'标签 2',20,fill=INK,weight=700))
        probs=demo.softmax(scores,2)
        for k,v in enumerate(probs):
            yy=y+9+k*55
            add(text(1025,yy+22,str(demo.LABELS[k]),22,COLORS[k],700),
                rect(1065,yy,338,26,PANEL2,'none',0,4),hbar(1065,yy,338,26,v,COLORS[k]),
                text(1500,yy+22,f'{v:.2%}',20,INK,700,anchor='end'))
        add(text(1025,y+202,'更像 7 的写法' if j else '更像 3 的写法',20,COLORS[j+1],700))
    add(line(805,416,1508,416,LINE,1.6,'6 6'))
    for j,(v,desc) in enumerate([('146 → 74','MNIST · 小模型测试错误数'),('60.8%','语音 · 蒸馏单模型帧准确率'),('10.7%','语音 · 蒸馏单模型词错误率'),('61 位专才','JFT · 与通才组成集成')]):
        x=60+375*j
        add(rect(x,757,355,90,PANEL,LINE,1,9),text(x+18,797,v,28,BLUE,700),text(x+18,830,desc,17,MUTED))


def temperature():
    begin(1,'温度与概率  ·  §1，式 1','温度升高，排在后面的答案有多少机会被看见？','教师对 2、3、7 给出原始分数 (4, 2, −4)。三幅图只改变 softmax 温度，横轴均从 0 到 100%。')
    for j,t in enumerate((1,2,8)):
        x=60+499*j
        p=demo.softmax(demo.V,t)
        panel(x,177,482,450,f'温度 T = {t}', ['分数原样进入 softmax','先把三个分数都除以 2','先把三个分数都除以 8'][j])
        for k,v in enumerate(p):
            y=296+77*k
            add(text(x+26,y+24,str(demo.LABELS[k]),23,COLORS[k],700),
                rect(x+64,y,270,30,PANEL2,'none',0,4),hbar(x+64,y,270,30,v,COLORS[k]),
                text(x+455,y+24,f'{v:.3%}',21,INK,700,anchor='end'))
        add(note(x+24,536,434,f'3 的概率是 7 的 {p[1]/p[2]:.2f} 倍',COLORS[j],60,20))
    takeaway(651,[('顺序  ·  单个样本','第一名仍然是 2','正温度不改变同一组分数的大小次序。'),
                   ('比例  ·  比较两个备选','p(3) / p(7) = exp(6 / T)','温度越高，两个概率的比值越接近 1。'),
                   ('取舍  ·  需要验证','T 趋于无穷时，三类趋于等概率','次选的可靠性和学生的容量都会影响选择。')])


def training():
    begin(2,'训练流程  ·  §2','学生只算一份分数，两道题用不同的温度','同一个输入分别交给教师和学生。蓝色为软目标分支，绿色为真实标签分支，橙色为学生的可训练部分。')
    panel(60,175,1006,465,'① 两条损失在哪里汇合？','框内 T 为蒸馏温度。两条分支都把学习信号送回学生。')
    for y,desc,col in [(290,'教师分数 v',BLUE),(417,'学生分数 z',ORANGE),(544,'真实标签 y',GREEN)]:
        add(node(98,y,184,57,desc,col,21))
    for y,desc,col in [(290,'教师分布 p(T)',BLUE),(390,'学生分布 q(T)',BLUE),(480,'学生分布 q(1)',GREEN)]:
        add(node(378,y,207,57,desc,col,20))
    add(arrow(290,318,369,318,BLUE,2.4),poly_arrow([(290,445),(324,445),(324,418),(369,418)],BLUE,2.4),
        poly_arrow([(307,445),(307,508),(369,508)],GREEN,2.4),
        node(680,325,155,82,'软目标损失',BLUE,20),
        node(680,498,155,82,'标签损失',GREEN,20),
        node(897,404,142,93,'加权求和',ORANGE,20))
    for y,end,col in [(318,346,BLUE),(418,386,BLUE),(508,520,GREEN)]:
        add(arrow(594,y,673,end,col,2.4))
    add(poly_arrow([(289,573),(629,573),(629,558),(673,558)],GREEN,2.4),
        arrow(841,366,892,427,BLUE,2.4),arrow(841,537,892,472,GREEN,2.4))
    panel(1087,175,453,465,'② 同一张 2 的两份目标','三分类手算，T = 2。')
    table(1112,293,[95,154,154],[['类别','软目标','硬标签']]+
          [[str(k),f'{v:.2%}',str(int(k==2))] for k,v in zip(demo.LABELS,demo.softmax(demo.V,2))],60,20,1)
    add(note(1112,555,403,'真实标签缺失时可单用软目标。',GREEN,56,18))
    takeaway(662,[('教师  ·  固定参数','单个大模型或多个模型的集成','为迁移集中的每个样本提供一份分布。'),
                   ('学生  ·  共同优化','软项乘 T²，再与硬项加权','教师和学生的软分支用相同温度。'),
                   ('部署  ·  回到 T = 1','只运行训练好的学生','部署成本取决于选用的学生结构。')])


def gradient():
    begin(3,'梯度  ·  式 2–4','两个模型都答对了，为什么还要提高 3 的分数？','三分类算例。教师和学生只交换了两项次选分数。右表单独计算类别 3 的软目标梯度，不含硬标签损失。')
    panel(60,177,710,463,'① 教师与学生  ·  T = 2','每列对应一个类别。真实答案为 2，蓝色高亮行是教师给的目标。')
    table(86,282,[205,145,145,158],[['类别','2','3','7'],['教师分数','4','2','−4'],['学生分数','4','−4','2'],
          ['教师概率']+[f'{p:.2%}' for p in demo.softmax(demo.V,2)],
          ['学生概率']+[f'{p:.2%}' for p in demo.softmax(demo.Z,2)]],50,20,3)
    add(note(86,552,656,'软项对 2 的梯度为零，对 3 和 7 的梯度大小相同、方向相反。',BLUE,61,18))
    panel(790,177,750,463,'② 负梯度意味着更新时要增加这项分数','未缩放梯度为 (q₃ − p₃) / T。最右列将它乘回 T²。')
    rows=[['T','未缩放','乘 T² 后','高温近似']]
    for t in (1,2,4,8,20,100):
        g=demo.objective(demo.V,demo.Z,t)[1][1]
        rows.append([str(t),f'{g/t**2:.6f}',f'{g:.4f}','−2.0000'])
    table(818,280,[91,199,199,200],rows,47,19,6)
    takeaway(660,[('链式法则','第一项 1 / T 来自分数除以 T','求导变量为学生的原始分数。'),
                   ('高温展开','概率差还会按 1 / T 缩小','两项相乘，未缩放梯度的量级约为 1 / T²。'),
                   ('逐样本去均值','极限值为 (−4 − 2) / 3 = −2','本例师生均值相同，去均值的两项抵消。')])


def mnist():
    begin(4,'手写数字  ·  §3','没见过 3 的学生，认出了多少张 3？','左边是完整迁移集，右边另做一次实验，迁移时删除所有数字 3 的图片。两边的教师都见过 3。')
    panel(60,175,646,475,'① 完整迁移集  ·  测试错误数','同一个小模型增加软目标任务，蒸馏温度为 20。')
    for i,(name,v,col) in enumerate([('小模型',146,FAINT),('蒸馏后',74,BLUE),('大教师',67,GREEN)]):
        y=304+83*i
        add(text(88,y+26,name,20,INK,700),hbar(210,y,400,35,v/150,col,str(v),22))
    add(note(85,555,596,'小模型少错 72 张，离教师还差 7 张。',BLUE,62,20))
    panel(727,175,813,475,'② 迁移集删掉 3  ·  只调一个输出偏置','1010 张真实的 3 中，被认出的比例是召回率。其他类错误由总数减去 3 的错误。')
    table(750,291,[206,158,194,204],[['偏置增量','原样','加 3.5','数量变化'],
          ['3 认错','133','14','减少 119'],['其他类认错','73','95','增加 22'],
          ['合计认错','206','109','减少 97'],['3 的召回率','86.83%','98.61%','提高 11.78 点']],49,19,3)
    add(note(750,555,762,'3.5 按测试集整体表现选取，98.6% 属于事后校准结果。',ORANGE,62,19))
    takeaway(671,[('未调偏置','877 / 1010','学生仍然接收教师对 3 的软概率。'),
                   ('调高偏置','996 / 1010','更愿意回答 3，也会增加其他类的错误。'),
                   ('怎样重新评测','把选偏置留给验证集','选定后冻结偏置，再跑一次独立测试。')])


def speech():
    begin(5,'语音识别  ·  表 1、5','十个模型教出一个学生，哪些收益留下来了？','左侧比较全量训练下的声学模型。右侧只改变学生能用的数据与目标类型。帧准确率越高越好，词错误率 WER 越低越好。')
    for j,rows in enumerate((demo.SPEECH,demo.SMALL)):
        x=60+j*751
        panel(x,178,729,467,['① 把十个模型的预测教给单模型','② 学生只用 3% 的训练样本'][j],
              ['约 8500 万参数的单模型，最高分来自十模型集成。','全量教师生成软目标。这里比较训练帧与测试帧。'][j])
        table(x+26,291,[242,220,214],[['系统','帧准确率','WER'] if not j else ['训练设置','训练帧准确率','测试帧准确率']]+
              [[s,f'{a:.1f}%',f'{b:.1f}%'] for s,a,b in rows],57,20,3)
        add(note(x+26,543,676,['(60.8 − 58.9) / (61.1 − 58.9) ≈ 86.4%','57.0 − 44.5 = 12.5 个百分点'][j],
                 [BLUE,GREEN][j],73,22))
    takeaway(665,[('表 1  ·  以增益为分母','学生保留约 86.4% 的帧准确率增益','单看帧准确率，学生仍低 0.3 个百分点。'),
                   ('表 1  ·  解码后看词','两者 WER 均报告为 10.7%','显示精度相同，无法推断逐词输出一致。'),
                   ('表 5  ·  少量数据','硬标签训练分数高，测试分数低','3% 限定学生用量，教师已经看过全量。')])


def specialists():
    begin(6,'JFT 专家集成  ·  式 5，表 2–4','通才认出桥，专才再分辨是哪种桥','通才覆盖 1.5 万个标签。每位专才只保留 300 类，其余合为“其他”。下面用四类缩小演示概率怎样对齐。')
    panel(60,177,836,478,'① 融合时，先把全局分布折成专才能读的格式','示例中专才只区分两种桥。优化目标是让同一份全局分布兼顾通才和活跃专才。')
    for j,(s,v) in enumerate([('斜拉桥',.4),('悬索桥',.3),('汽车',.2),('树',.1)]):
        x=92+j*198
        add(node(x,300,169,78,[s,f'{v:.2f}'],BLUE,19))
        add(arrow(x+84,385,[176,374,671,671][j],465,GREEN,2.5))
    add(node(92,474,169,73,'斜拉桥  0.40',GREEN,19),node(290,474,169,73,'悬索桥  0.30',GREEN,19),
        node(488,474,367,73,'其他  0.20 + 0.10 = 0.30',GREEN,19),
        text(92,606,'蓝色是待求分布 q 的一个候选值，绿色是折叠后的 q。',18,MUTED))
    panel(915,177,625,478,'② 61 位专才加入通才  ·  表 3','专才覆盖的类别可以重叠。整体和条件准确率分开看。')
    table(940,292,[200,170,204],[['Top-1','整体','条件'],['通才','25.0%','43.1%'],['加入专才','26.1%','45.9%'],['提升','1.1 点','2.8 点']],57,20,2)
    add(note(940,549,574,'整体相对提升 1.1 / 25.0 = 4.4%。',GREEN,72,20))
    takeaway(677,[('训练  ·  分组','对通才的预测协方差做聚类','从通才初始化，专才可以独立训练。'),
                   ('推理  ·  选择','用通才第一名激活相关专才','每张图分别优化全局分布。'),
                   ('边界  ·  §8','结果属于集成系统','作者尚未将这些专才成功蒸回单模型。')])


def transfer():
    begin(7,'配套实验  ·  合成数据','只教两端，中间的 3 从哪里来？','三分类线性学生只在 x = −1 和 +1 训练。曲线是训练后以 T = 1 计算的概率。此图为独立教学实验，不是 MNIST 测量。')
    for j in (0,1):
        x=60+751*j
        w=demo.train(j)
        mid=demo.softmax(demo.predict(w,0))[1]
        panel(x,177,729,480,['① 只学硬标签','② 只学软分布  ·  训练温度 2'][j],
              ['左端标签为 2，右端标签为 7。','两端都把 3 排在第二位。'][j])
        for a in (0,.5,1):
            y=581-268*a
            add(line(x+93,y,x+680,y,LINE,1.2,'5 5'),text(x+76,y+6,f'{a:.0%}',16,MUTED,anchor='end'))
        for k,c in enumerate(COLORS):
            add(circle(x+346+106*k,241,6,c,c),text(x+362+106*k,247,f'类别 {demo.LABELS[k]}',16,c,600))
            pts=[]
            for n in range(161):
                p=demo.softmax(demo.predict(w,n/80-1))[k]
                pts.append(f'{x+93+587*n/160:.2f} {581-268*p:.2f}')
            add(path('M'+' L'.join(pts),c,3.8))
        add(line(x+386.5,313,x+386.5,581,FAINT,1.4,'5 5'),
            circle(x+386.5,581-268*mid,7,WHITE,GREEN,3),
            ctext(x+386.5,581-268*mid-27,f'{mid:.2%}',20,fill=GREEN,weight=700))
        for k,s in enumerate(['−1','0','+1']):
            add(ctext(x+93+293.5*k,613,s,18,fill=INK))
    takeaway(676,[('相同条件','从全零参数开始训练 5000 步','两边的输入、模型和学习率相同。'),
                   ('中点  ·  从未训练','软目标学生把 3 排在首位','线性分数在中点取两端分数的平均值。'),
                   ('反例  ·  换一个非线性教师','两端相同，中点可以完全不同','能否迁移还取决于样本覆盖和模型假设。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    # A large teacher distribution and a smaller one of the same shape.
    for x,k in [(531,1),(847,.72)]:
        for j,h in enumerate([173,99,40]):
            add(rect(x+j*66*k,491-h*k,51*k,h*k,ORANGE if j==1 else navy,'none',0,7))
    add(arrow(743,436,816,436,navy,6),ctext(768,600,'知识蒸馏',88,fill=navy,weight=800))
    art=[document(''.join(P),1536,1024)]
    svg=dest/'cover.svg'
    svg.write_text(''.join(art),encoding='utf-8')
    if '--svg-only' not in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            png=str(Path(tmp)/'cover.png')
            raster(str(svg),png,1536,1024)
            crop=Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
            subprocess.run([sys.executable,str(crop),png,str(dest.parent)],check=True)


def preview():
    from PIL import Image
    dest = Path(__file__).resolve().parents[1]
    sheet = Image.new("RGB", (1932, 2196), "#CBD5E1")
    for i, name in enumerate(NAMES):
        with Image.open(dest / f"{name}.png") as im:
            sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS),
                        (972 * (i % 2), 552 * (i // 2)))
    sheet.save(dest / "preview.png")


if __name__ == '__main__':
    for i,draw in enumerate([cover,temperature,training,gradient,mnist,speech,specialists,transfer]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
