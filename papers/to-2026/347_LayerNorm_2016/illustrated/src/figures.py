"""LayerNorm · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
import subprocess
import sys

from lib import (
    BLUE, BLUE_LL, GREEN, GREEN_LL, INK, LINE, MUTED, ORANGE, ORANGE_LL,
    PANEL, PANEL2, arrow, box, ctext, document, footer, header, line, mix,
    poly_arrow, raster, rect, render, text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import layernorm_minimal as demo

NAMES = ["00-cover", "01-axes", "02-forward", "03-rnn", "04-geometry", "05-results", "06-limits", "07-transformer"]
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


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def matrix(x, y, step, col, shift=2, labels=True):
    """Highlight the reference set for the third feature of A."""
    c = BLUE if col else GREEN
    for j in range(4):
        if labels:
            add(ctext(x+(j+.5)*step, y-24, f'特征 {j+1}', 15, fill=MUTED))
        for i in range(2):
            on = j==2 if col else i==0
            a, b = x+j*step, y+i*step*.8
            target = i==0 and j==2
            add(rect(a+4,b+4,step-8,.8*step-8,c if target else LIGHT[c] if on else PANEL,
                     c if on else LINE,2 if on else 1,6),
                ctext(a+step/2,b+step*.4,str(demo.ROW[j]+i*shift),23,
                      weight=700,fill=WHITE if target else c if on else MUTED))
    for i,label in enumerate('AB'):
        add(ctext(x-18,y+(i+.5)*step*.8,label,18,fill=INK,weight=700))


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,157,'LayerNorm',60,INK,800),
        text(60,214,'Layer Normalization  /  层归一化',29,INK,700),
        text(60,287,'同一个 5，为什么横着算是正数，竖着算是负数？',24,INK,700),
        text(60,328,'Jimmy Lei Ba、Jamie Ryan Kiros、Geoffrey E. Hinton   ·   2016.07',17,MUTED),
        rect(60,359,692,187,PANEL,LINE,1.4,12),text(83,399,'一句话',18,INK,700),
        text(83,442,['让一个样本的隐藏单元彼此作参照，算出这一层的均值','和标准差。循环网络每读一步就重新计算一次，所有时刻','共用学到的增益和偏置。'],21,INK,500,lh=1.6),
        text(60,590,'目录',18,MUTED,700))
    for i,s in enumerate(['换个同批样本试试','一行数的完整计算','循环网络的三处归一化','哪些变化被抵消了','检索与句向量成绩','能快多少，何时失效','走到 Transformer']):
        add(text(60+345*(i%2),626+32*(i//2),f'{i+1:02d}   {s}',18,INK,500))
    panel(790,60,750,676,'固定样本 A 的第三个特征  ·  手算','同样两行输入，深色格是要算的数，浅色格与它共用统计量。')
    for i,(t,s,v,c) in enumerate([('训练态 BN','第三列均值 6','−1.000',BLUE),('层归一化 LN','第一行均值 4','+0.447',GREEN)]):
        y=216+224*i
        matrix(855,y,87,i==0,labels=False)
        add(text(1250,y+25,t,21,c,700),text(1250,y+66,s,18,MUTED),text(1250,y+122,v,36,c,800))
    add(line(821,398,1508,398,LINE,1.5,'6 6'),
        note(820,652,687,'两种结果均取仿射变换前的值，忽略数值稳定项。',ORANGE,55,18))
    for i,(v,s) in enumerate([('1 个样本','也能沿特征维计算统计量'),('60%','图文检索达到最佳验证结果的用时比'),('46.6% → 48.5%','给图找描述的 R@1  ·  表 2'),('约 700 步','手写生成的平均序列长度  ·  §6.5')]):
        x=60+374*i
        add(rect(x,760,358,87,PANEL,LINE,1,10),text(x+17,798,v,27,BLUE,700),text(x+17,830,s,16,MUTED))


def axes():
    begin(1,'统计范围  ·  式 2、3','保留第一行，换掉第二行，谁的输出会变？','二维输入，行表示不同样本，列表示同一层的不同特征。只改 B 的值，始终计算 A 的第三个特征。为方便手算，取 ε = 0。')
    for i,(title,shift) in enumerate([('① 样本 B 整行比 A 高 2',2),('② 样本 B 整行比 A 低 2',-2)]):
        x=60+750*i
        panel(x,176,730,461,title,'蓝色沿列统计，绿色沿行统计。两张表里的输入完全相同。')
        for j in range(2):
            matrix(x+50+j*353,325,75,j==0,shift)
        batch=[demo.ROW,[v+shift for v in demo.ROW]]
        bn=demo.training_bn(batch,0)[0][2]
        ln=demo.standardize(demo.ROW,0)[0][2]
        add(node(x+27,484,330,66,f'BN    (5 − {5+shift//2}) / 1 = {bn:+.0f}',BLUE,20),
            node(x+379,484,325,66,f'LN    (5 − 4) / √5 ≈ {ln:+.3f}',GREEN,19),
            ctext(x+365,593,f'第三列均值为 {5+shift//2}，第一行均值为 4。',18,fill=MUTED))
    takeaway(658,[('训练态 BN','−1 → +1','另一行会改变第三列的统计量。'),('LN','+0.447 → +0.447','A 的四个数没变，输出就不会变。'),('适用条件','别把训练态与推理态混用','常规 BN 在评估时可以使用固定统计量。')])


def forward():
    begin(2,'前向计算  ·  式 3、5、15–16','一行数经过三次变换，哪一步的均值为零？','同一行共用统计量，每个位置各有自己的增益和偏置。这里忽略 ε，数值显示到小数点后三位。')
    panel(60,178,868,466,'① 从输入到输出  ·  教学参数','先减均值，再除标准差，最后逐列乘增益、加偏置。')
    z,mu,v,s=demo.standardize(demo.ROW,0)
    out=demo.layer_norm(demo.ROW,demo.GAIN,demo.BIAS,0)
    table(87,280,[203,153,153,153,153],[['步骤','特征 1','特征 2','特征 3','特征 4'],
        ['输入 x',*demo.ROW],['减去均值',-3,-1,1,3],['标准化 z',*[f'{a:.3f}' for a in z]],
        ['增益 γ',*demo.GAIN],['偏置 β',*demo.BIAS],['输出 y',*[f'{a:.3f}' for a in out]]],47,19,3)
    panel(948,178,592,466,'② 跟着第二个数 3 往下算')
    for i,(a,b,c) in enumerate([('均值','(1 + 3 + 5 + 7) / 4 = 4',BLUE),('方差','(9 + 1 + 1 + 9) / 4 = 5',BLUE),
                             ('标准差',f'√5 ≈ {s:.3f}',BLUE),('标准化','(3 − 4) / √5 ≈ −0.447',GREEN),('仿射','2 × (−1 / √5) + 1 ≈ 0.106',ORANGE)]):
        yy=264+i*67
        add(node(978,yy,113,48,a,c,17),ctext(1116,yy+24,b,19,anchor='start',weight=500))
    takeaway(667,[('中心化','减均值后，四个数相加为零','标准化之后仍保持这个性质。'),('逐维仿射','输出均值约为 −0.280','不同位置可以学习不同的尺度和零点。'),('工程实现','分母改为 √(方差 + ε)','整行相等时，ε > 0 可避免除以零。')])


def rnn():
    begin(3,'循环模型  ·  式 4、20–22、29–31','每一步重新算统计量，记忆沿哪条路继续传？','左图示意普通循环网络，右图是阅读理解与手写实验的 LSTM。每个 LN 模块有自己的参数，同一模块跨时间共享。')
    panel(60,178,619,462,'① 统计量随时刻改变','每行代表同一个样本在一个时刻的隐藏层输入。')
    table(86,288,[104,269,94,96],[['时刻','四维输入','均值','标准差'],['t = 1','1，3，5，7','4','√5'],['t = 2','2，6，10，14','8','2√5'],['t = 3','6，8，10，12','9','√5']],51,18,1)
    add(note(88,536,563,'三行标准化后相同  ·  示例忽略 ε',GREEN,60,19))
    panel(699,178,841,462,'② 把下一步要用的记忆与当前输出分开','输入与上一步隐藏状态的投影分别归一化，再相加并加偏置。')
    for i,t in enumerate(['输入投影','历史投影']):
        y=278+i*74
        add(node(730,y,146,54,t,BLUE,17),arrow(884,y+27,923,y+27,BLUE,2),
            node(932,y,93,54,'LN',GREEN,18),poly_arrow([(1031,y+27),(1064,y+27),(1064,342),(1096,342)],MUTED,2))
    add(node(1104,311,140,62,'合并与分门',BLUE,17),arrow(1251,342,1305,342,BLUE,2),
        node(1313,311,194,62,'更新记忆 cₜ',BLUE,18),arrow(1410,381,1410,435,BLUE,2),
        node(1313,443,194,60,'传给下一步',BLUE,17),
        poly_arrow([(1360,377),(1360,407),(1174,407),(1174,440)],GREEN,2.2),
        node(1104,449,140,54,'LN(cₜ)',GREEN,18),arrow(1095,476,1045,476,GREEN,2),
        node(730,449,305,54,'tanh 后乘输出门 → hₜ',GREEN,17),
        note(726,548,783,'绿色分支用于读出，蓝色分支保留更新后的记忆。图中省略前一记忆与各门的连线。',BLUE,55,16))
    takeaway(659,[('普通 RNN','一次 LN','先把两路投影相加，再做归一化。'),('阅读与手写 LSTM','两处投影，一处记忆读出','门向量拼接后按整条投影计算统计量。'),('DRAW','只处理记忆读出','论文对不同任务采用了不同的放置方法。')])


def geometry():
    begin(4,'不变性与反向传播  ·  表 1、式 6–7，右图为推导','整行加十可以抵消，只改一个数却牵动整行','左表跟踪第三项标准化值，右图考察第三项对四个输入的敏感度。标准化阶段取 ε = 0，方差非零。')
    panel(60,178,757,462,'① 哪些改动会改变第三项？','缩放与平移针对进入 LN 的整个向量。')
    rows=[['变换','输入向量','第三项 z']]
    for label,values in [('原始',demo.ROW),('整行加 10',[11,13,15,17]),('整行乘 2',[2,6,10,14]),('整行乘 −1',[-1,-3,-5,-7]),('只把 7 改成 11',[1,3,5,11])]:
        rows.append([label,'，'.join(map(str,values)),f'{demo.standardize(values,0)[0][2]:+.3f}'])
    table(90,289,[213,283,197],rows,51,18,1)
    panel(837,178,703,462,'② 只从第三个输出传回梯度','上游梯度为 (0, 0, 1, 0)，对输入的四项导数如下。')
    dx=demo.backward(demo.ROW,[1]*4,[0,0,1,0],0)[0]
    for j,v in enumerate(dx):
        y=310+j*63
        c=BLUE if v>0 else ORANGE
        add(ctext(876,y,f'输入 {j+1}',18,anchor='start'),rect(1136+min(0,v*748),y-13,abs(v*748),26,c,'none',0,4),
            ctext(1486,y,f'{v:+.4f}',19,fill=c,weight=700,anchor='end'))
    add(line(1136,279,1136,529,MUTED,1.4),note(866,556,645,'四项之和为零，和中心化向量的点积也为零。',GREEN,55,18))
    takeaway(659,[('平移','整行共同变化被抵消','均值跟着移动，每一项的差值不动。'),('正缩放','分子与标准差同比放大','固定 ε 大于零时，这条性质只近似成立。'),('耦合','第三个输出也依赖其余输入','四个特征共同决定均值与分母。')])


def results():
    begin(5,'检索与句向量  ·  论文图 1、3，表 2、3','更快到达最佳验证点，最终成绩提高了多少？','检索实验改动句子编码器 GRU。右表看另一组 Skip-thoughts 实验，固定为 100 万次训练迭代。')
    panel(60,178,755,464,'① MSCOCO 图文检索  ·  五个测试划分的均值','比较作者重跑的 OE 和 OE + LN。R@1 越高越好，平均名次越小越好。')
    table(87,279,[259,120,145,174],[['方向与指标','OE','OE + LN','变化'],['给图找描述 R@1','46.6%','48.5%','+1.9 个百分点'],
        ['给句找图 R@1','37.8%','38.9%','+1.1 个百分点'],['描述平均名次','5.2','5.1','−0.1'],['图像平均名次','7.9','7.6','−0.3']],46,17,1)
    for j,(name,k,c) in enumerate([('OE',1,BLUE),('OE + LN',.6,GREEN)]):
        y=552+45*j
        add(ctext(91,y,name,16,anchor='start',weight=700),rect(210,y-11,k*430,22,c,'none',0,5),
            ctext(227+k*430,y,f'{k:.0%}',17,anchor='start',fill=c,weight=700))
    panel(835,178,705,464,'② Skip-thoughts  ·  同等迭代预算','SICK 的相关系数越大越好，均方误差越小越好。')
    table(862,283,[304,160,182],[['下游指标','作者基线','加 LN'],['SICK  ·  Pearson','0.842','0.854'],['SICK  ·  Spearman','0.767','0.785'],
        ['SICK  ·  MSE','0.298','0.277'],['影评 MR','77.3%','79.5%'],['产品评论 CR','81.8%','82.6%'],['主客观 SUBJ','92.6%','93.4%'],['观点 MPQA','87.9%','89.0%']],41,18,3)
    takeaway(660,[('左图条形  ·  相对用时','达到最佳验证点用时约 60%','换算为节省约 40%，只限该检索实验。'),('右表  ·  相同预算','五项下游任务均有改善','编码器宽度为 2,400，使用 BookCorpus。'),('再延长到约 170 万次','MR 反而从 79.5% 到 79.4%','这组预算更大，原论文另列一行。')])


def limits():
    begin(6,'实验边界  ·  论文图 2、4、5、6，§6.2、§6.4–6.7','更快收敛和最后更准，要看两份证据','下方是论文报告的实验条件与结论。没有精确终值的曲线只做定性描述。')
    blocks=[
        ('阅读填空  ·  CNN 新闻语料','每篇限制为四句，LN 放在 LSTM 内。','验证错误率下降更快，最终也更低。','这里只报告验证结果。CNN 是语料名。',BLUE),
        ('DRAW  ·  二值化 MNIST','64 次观察，256 个 LSTM 隐藏单元。','200 轮后，测试指标为 82.36 → 82.09 nats。','收敛速度接近基线的两倍，终值仅差 0.27。',GREEN),
        ('手写轨迹  ·  IAM-OnDB','批量为 8，一行笔迹平均约 700 步。','更早达到相近的对数似然。','三层 LSTM，每层 400 个单元。',BLUE),
        ('全连接 MNIST  ·  784–1000–1000–10','比较批量 128 和 4，只处理隐藏层。','小批量下，LN 仍能有效降低训练损失。','末层保留原始尺度，避免改变分类置信度。',GREEN)]
    for j,(t,a,b,c,col) in enumerate(blocks):
        x,y=60+j%2*750,178+j//2*239
        panel(x,y,730,220,t,a)
        add(note(x+22,y+97,686,b,col,53,19),text(x+26,y+190,c,18,MUTED))
    takeaway(659,[('卷积网络  ·  初步实验','BN 的结果更好','LN 比不归一化收敛快，仍落后于 BN。'),('作者提出的解释','边界与中心的响应可能不同','这是对卷积实验的猜想，尚未单独验证。'),('读图时','先核对横轴和数据划分','迭代次数、训练时间和测试误差分开读。')])


def transformer():
    begin(7,'后续应用  ·  Transformer（2017）、Pre-LN 分析（2020）','在 Transformer 里，归一化看哪些数，又放在哪里？','这页连接后来的模型。2016 年论文的原始实验集中在循环网络与前馈网络。')
    panel(60,178,664,462,'① 每个位置各算一次  ·  示例','一条序列有三个位置，每个位置四个特征。')
    for j,row in enumerate([demo.ROW,[9,4,2,1],[6,8,10,12]]):
        y=290+78*j
        add(ctext(89,y+26,f'位置 {j+1}',18,anchor='start'))
        for i,v in enumerate(row):
            add(node(175+i*79,y,69,52,str(v),GREEN if j==1 else MUTED,19))
        add(arrow(497,y+26,545,y+26,INK,2),ctext(560,y+26,f'均值 {sum(row)/4:g}',18,anchor='start',weight=700))
    add(note(86,549,614,'输入形状 [B, T, D] 时，LayerNorm(D) 只沿 D 计算。',GREEN,56,18))
    panel(744,178,796,462,'② 先看加号，再找 LN','F 代表注意力或前馈子层。弯线是残差支路。')
    for j,(label,names,colors) in enumerate([('Post-LN',['x','F','+','LN','输出'],[MUTED,BLUE,ORANGE,GREEN,MUTED]),
                                              ('Pre-LN',['x','LN','F','+','输出'],[MUTED,GREEN,BLUE,ORANGE,MUTED])]):
        y=325+173*j
        add(text(774,y+35,label,19,INK,700))
        chain(891,y,names,[70,81,80,81,84],colors,gap=38,h=56)
        dest=1158 if j==0 else 1276
        add(poly_arrow([(926,y-3),(926,y-44),(dest,y-44),(dest,y-5)],ORANGE,2.5),
            text(891,y+88,['先把 x 加回去，再做 LN。','先给 F 归一化输入，x 直接到加号。'][j],17,MUTED))
    takeaway(659,[('一个常见错误','把时间 T 也放进统计范围','自回归任务里可能因此读到未来位置。'),('另一个常见错误','把训练态和推理态混为一谈','LN 两种模式都从当前输入计算统计量。'),('延伸阅读  ·  系列 98','残差结构改变梯度通路','训练稳定性还与初始化、深度和优化有关。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    for j in range(3):
        for i in range(5):
            x=768+(i-2)*78
            y=416+(j-1)*63
            color=navy if j==1 else '#c3d3ed'
            if (j,i)==(1,3):
                color=ORANGE
            add(rect(x-29,y-21,58,42,color,'none',0,9))
    add(rect(557,381,422,70,'none',navy,6,16),ctext(768,585,'LayerNorm',90,fill=navy,weight=800))
    art = document(''.join(P),1536,1024)
    svg=dest/'cover.svg'
    svg.write_text(art,encoding='utf-8')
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
    for i,draw in enumerate([cover,axes,forward,rnn,geometry,results,limits,transformer]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
