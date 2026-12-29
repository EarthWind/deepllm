"""Inertial-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ["00-cover", "01-history", "02-residual", "03-mixer", "04-sampling", "05-clevrer", "06-pusht", "07-movic"]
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
import inertial_jepa_minimal as demo


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


# Mean over 125 videos at each step, aggregated from TianchiXu1/injepa
# results/movic_rollout.csv via demo.release_statistics(). No interpolated data.
MOVIC = [
    0.0249415579, 0.0442626161, 0.0602639077, 0.0699472240,
    0.0785074812, 0.0861033290, 0.0921672408, 0.0977094656,
    0.1015791453, 0.1047179441, 0.1075075133, 0.1079313268,
    0.1087758783, 0.1091752661, 0.1102382320, 0.1123643687,
    0.1134596078
]


def chart(x, y, w, h, values, label, color):
    """Hold out the sixth observation. The arrows show observed minus fitted."""
    baseline, r = demo.residual([[a] for a in values])
    low, high = min(values+[baseline[0]]), max(values+[baseline[0]])
    step = w/5
    def pos(i,v):
        return (x+i*step, y+h-(v-low)*h/(high-low))
    add(text(x,y-30,label,19,color,700))
    for i in range(6):
        add(line(x+i*step,y,x+i*step,y+h,LINE,1,'4 4'))
    for i in range(4):
        add(line(*pos(i,values[i]),*pos(i+1,values[i+1]),color,3))
    start = pos(4,values[4])
    expected = pos(5,baseline[0])
    actual = pos(5,values[5])
    add(line(*start,*expected,MUTED,2.5,'7 5'),line(*start,*actual,color,3))
    for i,v in enumerate(values):
        add(circle(*pos(i,v),8,color,WHITE,2))
    add(circle(*expected,9,WHITE,MUTED,3))
    direction=1 if r[0]<0 else -1
    xx=x+w+32
    add(arrow(xx,expected[1],xx,actual[1]-direction*3,ORANGE,2.4),
        ctext(xx+14,(expected[1]+actual[1])/2,f'{r[0]:+.0f}',20,anchor='start',fill=ORANGE,weight=700))


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,148,'Inertial-JEPA',54,INK,800),
        text(60,202,['Efficient Object-Centric World Modeling','Based on Inertial Residuals'],26,INK,700),
        text(60,290,'前五帧都走得好好的，第六帧发生了什么？',24,INK,700),
        text(60,329,'Tianchi Xu 等  ·  北京大学、RIMBOT   /   2026.12',17,MUTED),
        rect(60,359,692,187,PANEL,LINE,1.4,12),text(83,399,'一句话',18,INK,700),
        text(83,442,['暂时盖住最新一帧，沿着旧趋势推一次。揭开它，','量出各物体的实际读数和外推值相差多少。训练时，','让预测器把这些同时发生的变化和原录像一起看。'],21,INK,500,lh=1.6),
        text(60,590,'目录',18,MUTED,700))
    for i,s in enumerate(['第六帧属于哪一边','用五个数算出残差','变化如何在物体间传递','从 97 万个窗口里选样本','同样预算下的问答成绩','推方块时保留四条提示','连续预测十七步']):
        add(text(60+345*(i%2),626+32*(i//2),f'{i+1:02d}   {s}',18,INK,500))
    panel(790,60,750,676,'两个对象在同一时刻偏离趋势  ·  手算','横向为观测时间，纵向各取一维特征。空心点是假设趋势延续时的读数。')
    chart(850,227,542,144,[0,2,4,6,8,7],'A   /   本应到 10，实际为 7',BLUE)
    chart(850,498,542,95,[12]*5+[15],'B   /   本应仍是 12，实际为 15',GREEN)
    add(note(820,653,688,'橙色箭头从外推值指向实际值。两图纵轴独立，残差没有物理单位。',ORANGE,55,17))
    for i,(v,s) in enumerate([('1.96%','CLEVRER 世界模型训练窗口占比'),('90.14%','CLEVRER 验证集问答准确率'),('134 / 150','Push-T 规划成功次数'),('−20.15%','MOVi-C 末步 MSE 相对 C-JEPA')]):
        x=60+374*i
        add(rect(x,760,358,87,PANEL,LINE,1,10),text(x+17,798,v,27,BLUE,700),text(x+17,830,s,16,MUTED))


def history():
    begin(1,'训练全景  ·  式 1、2，论文图 2','先用前五帧解释第六帧，再用全部六帧预测未来','CLEVRER 的一个窗口有 16 个采样时刻，相邻时刻间隔两个原始视频帧。每帧由冻结编码器提取 7 个 128 维槽向量。')
    panel(60,179,1480,203,'① 编号从 0 开始。橙色的 5 是已经看见的最后一帧。')
    for i in range(16):
        x=87+90*i
        add(node(x,245,77,57,str(i),BLUE if i<5 else ORANGE if i==5 else GREEN,22))
    for x,w,t,c in [(87,437,'只用这五帧拟合趋势',BLUE),(537,77,'量偏差',ORANGE),(627,887,'十帧未来目标只参加损失计算',GREEN)]:
        add(line(x,318,x+w,318,c,2),ctext(x+w/2,345,t,18,fill=c,weight=700))
    panel(60,402,1480,234,'② 预测器看到的输入与它需要交出的答案')
    chain(89,486,['42 个历史槽','70 个未来查询','0 到 4 个残差提示'],[208,217,249],[BLUE,GREEN,ORANGE],gap=55,h=72)
    for x in [324,596]:
        add(circle(x,522,20,WHITE,WHITE),ctext(x,522,'+',26,weight=700))
    add(arrow(886,522,965,522,INK,2.5),node(977,486,224,72,'Transformer',BLUE,21),
        arrow(1213,522,1278,522,INK,2.5),node(1290,486,220,72,'70 个未来预测',GREEN,20),
        text(90,604,'查询标出要填的位置，训练时不会把未来槽的真值填进去。模型只为预测出的未来槽计算均方误差。',18,MUTED))
    takeaway(658,[('历史  ·  6 × 7','保留所有观测','最新状态与偏离趋势的程度同时可用。'),('目标  ·  10 × 7','冻结编码器产生对照值','梯度只更新预测器和可学习混合器。'),('推演  ·  CLEVRER','撤掉额外提示','一次联合预测 10 个未来时刻。')])


def residual():
    begin(2,'惯性残差  ·  式 3、表 A6','外推值是 10，观测值是 7，残差为什么是负的？','每个槽的每个特征维度各自拟合一条直线。这里挑出一维演算，数值只用于解释算法。')
    panel(60,178,735,462,'① 留出最后一次观测','实线连接观测值。灰虚线表示保持历史趋势的假设。')
    chart(119,340,516,191,[0,2,4,6,8,7],'特征值  ·  A',BLUE)
    for i,v in enumerate([0,2,4,6,8,7]):
        add(ctext(119+i*103.2,580,f'读数 {v}',16,fill=ORANGE if i==5 else MUTED))
    panel(815,178,725,462,'② 等间隔下，直线外推等于一次加权求和','系数由采样时间决定，训练时不更新。')
    table(841,290,[117,109,109,109,109,109],[['时刻','0','1','2','3','4'],['读数','0','2','4','6','8'],
        ['权重',*[f'{v:.1f}' for v in demo.weights(5)]],['乘积','0','−0.2','0.8','3.0','6.4']],47,19,2)
    add(text(851,532,'外推值 = 0 − 0.2 + 0.8 + 3.0 + 6.4 = 10',22,INK,700),
        note(843,558,668,'惯性残差 = 最新观测 − 外推值 = 7 − 10 = −3',ORANGE,59,20))
    takeaway(661,[('检查 1  ·  不变的读数','五个权重之和为 1','常量序列的残差为零。'),('检查 2  ·  恒定趋势','时刻与权重的点积为 5','最新读数若是 10，残差同样为零。'),('检查 3  ·  最短历史','用两点预测第三点','只看三帧时，残差等于二阶差分。')])


def mixer():
    begin(3,'残差混合  ·  式 4、5，表 A2','先让所有槽交换变化信息，再决定带走几条提示','混合器只接收归一化后的残差。原始历史另走一条完整路径，始终进入预测器。')
    panel(60,178,737,458,'① 同时看三个槽  ·  二维手算','示例取单位投影矩阵，省略时间嵌入。实际训练使用可学习投影。')
    table(87,282,[120,178,174,207],[['槽','原始偏差','单位向量','A 的注意力'],['A','(−3, 0)','(−1, 0)','0.576'],['B','(+3, 0)','(+1, 0)','0.140'],['C','(0, 0)','(0, 0)','0.284']],48,19,1)
    add(text(90,522,'假设训练中位数为 0，两维 MAD 分别为 1 和 2。',18,MUTED),
        note(87,556,682,'A 的混合结果约为 (−0.436, 0)，再加最后观测时刻的嵌入。',BLUE,56,18))
    panel(817,178,723,458,'② 训练时每个样本独立抽取数量 k','CLEVRER 和 MOVi-C 的上限 K = 4。每种数量的概率都是 20%。')
    for i in range(5):
        x=850+i*134
        add(ctext(x+57,315,f'k = {i}',20,weight=700))
        for j in range(4):
            add(rect(x+j*30,352,23,57,GREEN_L if j<i else PANEL,GREEN if j<i else LINE,1.6,5))
        add(ctext(x+57,449,'20%',19,fill=GREEN if i else MUTED,weight=700))
    add(text(851,519,'每行样本平均带 2 条提示。槽索引从全部候选中无放回抽取。',18,MUTED),
        note(846,556,665,'k = 0 时，没有任何残差提示，仍然保留完整的历史。',GREEN,56,18))
    takeaway(655,[('按维缩放','减中位数，再除以 MAD 加 ε','统计量只用训练集拟合，之后固定。'),('按槽比较','方向比原始幅度更直接','注意力数值不能直接当成碰撞概率。'),('预测时','Push-T 是例外','推方块时保留全部四个视觉残差。')])


def sampling():
    begin(4,'样本选择  ·  式 6、表 A3、附录第 12–13 页','同样挑出 19,058 个窗口，两个清单只重合 447 个','CLEVRER 有 10,000 条训练视频，每条提供 97 个可用起点。抽样单位是一个含历史与未来的窗口。')
    for x,c,title,sub,items in [
        (60,BLUE,'① 从事件标注出发','把事件放在第六次观测，后面的十帧用于预测。',
         ['22,678 个事件锚点','排除 3,493 个未来有新物体入画的锚点','再排除 127 个不在完整窗口集合中的锚点']),
        (810,GREEN,'② 从潜在变化出发','冻结特征经过 PCA 白化，比较最新偏差与此前水平。',
         ['对比前三个锚点的中位数，保留正增量','取增量最大的两个槽求和，应用相同入画过滤','抑制相邻峰值，选出得分靠前的窗口'])]:
        panel(x,178,730,465,title,sub)
        for j,s in enumerate(items):
            y=287+85*j
            add(node(x+43,y,644,56,s,c,18))
            if j<2:
                add(arrow(x+365,y+60,x+365,y+79,c,2))
        add(note(x+42,554,646,'19,058 个窗口  /  970,000 个候选  ≈  1.96%',c,59,19))
    takeaway(662,[('样本重合率','交集占并集 1.19%','变化分数识别事件的 AUROC 仅 50.50%。'),('更新次数  ·  30 轮','113,670 → 2,220','两种小样本清单的更新预算相同。'),('事件抽样  ·  VideoSAUR','世界模型训练 6.55 分钟','另有槽提取和 24.65 小时的问答训练。')])


def clevrer():
    begin(5,'CLEVRER  ·  表 1、2、A4','训练预算一样，哪种模型更能利用事件窗口？','固定 VideoSAUR 槽特征。左图每个配置平均三个训练种子。右图的单种子消融单独解读。')
    panel(60,178,819,465,'① 全部 5,000 条验证视频  ·  按问题计分（%）','每两行使用相同训练窗口。反事实题的准确率按整道题统计。')
    table(86,285,[201,166,125,138,129],[['窗口','模型','总体','反事实','预测'],
        ['全量','C-JEPA','88.10','63.74','85.14'],['全量','In-JEPA','89.77','69.79','87.20'],
        ['随机 2%','C-JEPA','87.03','60.43','80.56'],['随机 2%','In-JEPA','87.95','63.57','82.64'],
        ['事件 2%','C-JEPA','85.83','55.13','79.29'],['事件 2%','In-JEPA','90.14','71.11','87.33']],47,18,6)
    panel(899,178,641,465,'② 全量训练，保留完整历史','追加残差提示时，跨物体交换是否有用？')
    table(928,285,[222,169,183],[['混合器','总体（%）','反事实（%）'],['无','88.81','66.35'],['无参数','90.19','71.02'],['可学习','90.36','71.91']],53,18,3)
    add(text(929,541,'如果改用提示替换末次观测，学习式混合器得到',18,MUTED),
        note(927,564,586,'总体 89.82%   /   反事实 70.15%',ORANGE,53,19))
    takeaway(659,[('同一事件子集','反事实题相差 15.98 个百分点','71.11% 与 55.13% 来自两个模型。'),('同一模型  ·  In-JEPA','随机换成事件，总体增加 2.19 点','C-JEPA 在相同切换下反而下降 1.20 点。'),('题目看到了什么','只有预测题读入延长的轨迹','四类题共用一套联合训练的问答器。')])


def block(x,y,c,fill,angle=0):
    return (f'<g transform="translate({x} {y}) rotate({angle})">' +
            path('M-73 -70 H73 V-28 H23 V72 H-23 V-28 H-73 Z',c,3,fill)+'</g>')


def pusht():
    begin(6,'Push-T  ·  表 3、A5，附录第 12 页','推方块时，为什么要把四条提示留到规划阶段？','每次决策从三次观测计算四个视觉槽的残差。训练和规划都保留它们，使用全部专家演示。')
    panel(60,178,734,459,'① 每次选一段动作  ·  俯视示意','蓝色推杆推动绿色 T 形块，灰色轮廓表示目标姿态。')
    add(block(606,414,MUTED,PANEL2,22),block(272,417,GREEN,GREEN_L,-18),
        circle(130,443,33,BLUE_L,BLUE,3),arrow(172,437,224,423,BLUE,3),
        path('M357 432 C414 443 445 380 515 396',ORANGE,3.5,arrow=True,dash='8 7'),
        ctext(270,526,'当前状态',17,fill=GREEN,weight=700),ctext(607,526,'目标',17,fill=MUTED,weight=700),
        note(87,558,680,'CEM 每轮比较 300 条候选，保留 30 条，迭代 30 轮。',BLUE,54,18))
    panel(814,178,726,459,'② 固定规划协议  ·  论文主表','每个模型汇总三个评测种子、共 150 条轨迹。')
    table(844,284,[258,186,217],[['模型','每帧词元数','成功率（%）'],['DINO-WM-Reg.','196','90.00'],['OC-JEPA','6','74.00'],['C-JEPA  ·  遮 1 槽','6','87.33'],['In-JEPA','6','89.33']],47,18,4)
    add(note(843,558,668,'每帧 6 个基础词元含 4 个视觉槽、1 个自身状态、1 个动作。',GREEN,54,17))
    takeaway(656,[('论文表 3  ·  三个评测种子','134 / 150 成功','物体中心模型中最高，未超过 90.00%。'),('额外成对重跑  ·  论文第 6 页','86.67% → 90.67%','去掉与保留残差提示的对照。'),('作者公开记录  ·  单一评测种子','46 / 50 成功','这批记录只能复核其中一种评测设置。')])


def movic():
    begin(7,'MOVi-C  ·  论文图 3、表 A7，作者公开逐步记录','从第 8 帧开始，连续十七步都要靠模型自己走','观察 7 帧，每次预测 1 帧并送回历史。各方法使用同一组 125 条验证视频，每步用匈牙利算法匹配槽再算误差。')
    panel(60,178,846,462,'① In-JEPA 逐步平均 MSE  ·  越低越好','每个点汇总 125 条记录，来自作者公开的单个检查点。')
    for i in range(5):
        y=556-62*i
        add(line(171,y,853,y,LINE,1),ctext(149,y,f'{i*.03:.2f}',16,anchor='end',fill=MUTED))
    points=[]
    for j,m in enumerate(MOVIC):
        x=171+j*42.5
        points.append((x,556-m*62/.03))
        if j%2==0:
            add(ctext(x,580,str(j+1),17,fill=MUTED))
    add(path('M'+' L'.join(f'{x} {y}' for x,y in points),BLUE,3.5))
    for x,y in points:
        add(circle(x,y,5,WHITE,BLUE,3))
    add(text(854,293,'0.11346',19,BLUE,700,anchor='end'),ctext(517,612,'递归预测步数',17,fill=MUTED))
    panel(926,178,614,462,'② 只比较最后一步','作为参照，直接用直线外推到末步的误差为 2.17。')
    table(953,293,[276,273],[['模型','第 17 步 MSE'],['C-JEPA','0.14209'],['OC-JEPA','0.12196'],['In-JEPA','0.11346']],49,19,3)
    add(note(953,523,551,'相对 C-JEPA，末步下降 20.15%。',GREEN,52,19),
        ctext(1227,606,'全部 17 步平均降幅为 15.05%。',17,fill=MUTED))
    takeaway(658,[('另一项评测  ·  表 A7','999 条官方测试视频','覆盖全部预测步，基线换成 OCVP-Seq。'),('归一化前景误差  × 100','29.28 → 28.99','计算 1 减去匹配后的逐通道平均相关。'),('前景掩码 mIoU','15.58% → 16.81%','用同一个冻结解码器把预测槽还原为掩码。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    add(line(591,463,783,389,navy,10),line(783,389,947,326,navy,7,'13 15'),
        line(783,389,936,480,ORANGE,10),circle(947,326,20,WHITE,navy,8),
        circle(936,480,23,ORANGE,ORANGE),circle(591,463,17,navy,navy),
        circle(687,426,17,navy,navy),circle(783,389,20,navy,navy),
        ctext(768,590,'Inertial-JEPA',77,fill=navy,weight=800))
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
    for i,draw in enumerate([cover,history,residual,mixer,sampling,clevrer,pusht,movic]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
