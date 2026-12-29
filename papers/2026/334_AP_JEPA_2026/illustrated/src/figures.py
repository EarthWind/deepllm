"""AP-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ["00-cover", "01-rotation", "02-predictor", "03-subspace", "04-pairs", "05-results", "06-frozen", "07-planning"]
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
import ap_jepa_minimal as demo


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def axes(x, y, angle, r=99):
    for dx, dy in [(r, 0), (0, -r)]:
        add(line(x-dx,y-dy,x+dx,y+dy,FAINT,2,'6 5'))
    for a, col, t in [(-angle,BLUE,'1'),(-angle+90,GREEN,'2')]:
        dx,dy=r*math.cos(math.radians(a)), -r*math.sin(math.radians(a))
        add(line(x-dx,y-dy,x+dx,y+dy,col,4),circle(x+dx,y+dy,15,col,col),
            ctext(x+dx,y+dy,t,16,fill=WHITE,weight=700))
    add(circle(x,y,5,INK,WHITE))


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,148,'AP-JEPA',54,INK,800),
        text(60,202,['Resolving Rotational Ambiguity in JEPA','World Models with Anisotropic Predictors'],26,INK,700),
        text(60,290,'模型记住了肩和腕，为什么找不到肩的读数？',24,INK,700),
        text(60,329,'Carmen Wang  ·  Xin Gao   /   arXiv 预印本   /   2026.12',17,MUTED),
        rect(60,359,692,187,PANEL,LINE,1.4,12),text(83,399,'一句话',18,INK,700),
        text(83,442,['让每个坐标只用自己的当前值预测自己的未来值。','当两个因素变化快慢不同，混在一起会多付一笔误差。','再检查跨帧分布，防止慢因素的平方挤走快因素。'],21,INK,500,lh=1.6),
        text(60,590,'目录',18,MUTED,700))
    for i,s in enumerate(['换一组坐标会丢信息吗','逐维预测如何选方向','慢因素抢了两个位置','两帧一起检验什么','六项实验和受控对照','冻结模型后再选轴','加到规划器里有用吗']):
        add(text(60+345*(i%2),626+32*(i//2),f'{i+1:02d}   {s}',18,INK,500))
    panel(790,60,750,676,'同一组因素的两种表示  ·  二维示意','灰虚线标出物理因素方向，蓝、绿实线是编码器选的两根轴。')
    for x,a,t,v,col in [(984,45,'混合了两个因素','0.50',ORANGE),(1344,0,'每个因素各占一轴','1.00',GREEN)]:
        add(node(x-128,187,256,50,t,col,19))
        axes(x,390,a,112)
        add(ctext(x,558,'单坐标读出 R²',19,fill=MUTED),ctext(x,607,v,38,fill=col,weight=800))
    add(arrow(1118,390,1203,390,INK,3),note(820,657,688,'合用两根轴，两种表示都能完整读出因素。下页给出手算。',BLUE,52,18))
    for i,(value,desc) in enumerate([('0.778','六项平均 MCC  ·  表 2、3'),('+0.392','Reacher-hard 的 MCC 增量 · 表 6'),('8.9°','两帧标定后肩角误差  ·  表 18'),('85% → 100%','Two-Room 规划成功率  ·  表 5')]):
        x=60+374*i
        add(rect(x,760,358,87,PANEL,LINE,1,10),text(x+17,798,value,27,BLUE,700),text(x+17,830,desc,16,MUTED))


def rotation():
    begin(1,'旋转歧义  ·  式 1、4','把两根轴转过 45°，信息去了哪里？','手算例子。两个独立、标准化的因素 u 和 v，经过正交变换得到 y。横轴代表 u，纵轴代表 v。')
    for x,a,head,eq in [(60,0,'① 原始坐标','y₁ = u，y₂ = v'),(465,45,'② 两个读数都混合','y₁ = (u − v) / √2，y₂ = (u + v) / √2')]:
        panel(x,179,385,449,head)
        axes(x+192,388,a,122)
        add(note(x+19,548,347,eq,BLUE if not a else GREEN,55,17))
    panel(870,179,670,449,'③ 只给一个读数，能还原多少 u？','两根轴都给时，旋转后仍可用 (y₁ + y₂) / √2 还原 u。')
    table(900,300,[190,137,140,142],[['表示','MCC','单轴 R²','完整 R²'],['对齐','1.000','1.00','1.00'],['旋转 45°','0.707','0.50','1.00'],['旋转 90°','1.000','1.00','1.00']],54,19,2)
    add(text(904,561,['45° 时，任一读数和 u 的相关系数绝对值都等于 1 / √2。','平方后得到单轴最优线性读出的 R²。'],18,MUTED,lh=1.6))
    takeaway(658,[('稠密预测器','可以重新组合所有输入','把预测矩阵 W 一起换成 QWQᵀ 即可。'),('旋转不变的正则','也分不出这三种方向','正交旋转保留球形高斯分布。'),('目标','允许交换和翻转坐标','90° 只交换了两根轴并改变一个符号。')])


def predictor():
    begin(2,'各向异性预测器  ·  式 7、8','混合快慢两个因素，逐维预测会多付多少误差？','白化、可逆动力学下的总体手算。两个因素的一步相关分别为 0.9、0.5。误差按两个坐标求和。')
    panel(60,178,692,456,'① 一步滞后矩阵 K  ·  当前行，未来列','蓝色对角线给出逐维预测系数。橙色项需要借用另一维。')
    for x,a in [(126,0),(463,45)]:
        (u,b,v),_,_,_=demo.exact(a)
        add(ctext(x+105,298,f'旋转 {a}°',21,weight=700))
        for j,val in enumerate([u,b,b,v]):
            add(node(x+107*(j%2),330+95*(j//2),99,87,f'{val:.2f}',BLUE if j in (0,3) else ORANGE if val else MUTED,25))
    add(note(85,554,642,'45° 时，两个方向各多付 0.20²，合计 0.08。',ORANGE,54,19))
    panel(772,178,768,456,'② 相比稠密预测新增的误差','时间尺度相同，整条曲线会落在零线上。')
    for i in range(5):
        y=520-53*i
        add(line(885,y,1476,y,LINE,1),ctext(861,y,f'{.02*i:.2f}',16,anchor='end',fill=MUTED))
    pts=[]
    for i in range(91):
        _,dense,ap,_=demo.exact(i)
        pts.append(f'{885+i*6.55} {520-2650*(ap-dense)}')
        if i%15==0:
            add(ctext(885+i*6.55,549,f'{i}°',16,fill=MUTED))
    add(line(885,520,1475,520,GREEN,3,'8 5'),path('M'+' L'.join(pts),ORANGE,4),
        circle(1180,308,7,ORANGE,WHITE),ctext(1180,286,'最大值 0.08',18,fill=ORANGE,weight=700),
        ctext(1180,596,'旋转角度 θ     ·     额外误差 = 0.08 × sin²(2θ)',18,weight=700))
    takeaway(660,[('每一维只看自己','预测值 = 当前值 × 本维系数','系数用批内乘积之和除以当前平方和。'),('稠密预测','0.94 → 0.94','两个方向可以互相补偿。'),('逐维预测','0.94 → 1.02','要消掉这笔误差，编码器可以把轴转回去。')])


def subspace():
    begin(3,'子空间  ·  表 1、命题 2','误差更小的表示，为什么反而丢了一个因素？','沿用相关系数 0.9、0.5 的独立高斯例子。两套表示都通过白化检验，跨维滞后项也都为零。')
    for x,left,right,rho,formula,status,col in [(60,'慢因素 u','快因素 v','0.50','2 − 0.90² − 0.50² = 0.9400','保留两个因素',GREEN),(812,'慢因素 u','(u² − 1) / √2','0.81','2 − 0.90² − 0.81² = 0.5339','快因素完全消失',ORANGE)]:
        panel(x,178,728,459,('① 原始因素' if x==60 else '② 用慢因素的平方替掉快因素'),'每个槽位下方标出它和自身下一步的相关。')
        for j,(t,v) in enumerate([(left,'0.90'),(right,rho)]):
            xx=x+38+j*340
            add(node(xx,286,307,74,t,col if j else BLUE,22),ctext(xx+153,407,v,30,weight=700,fill=col if j else BLUE))
        add(line(x+32,450,x+696,450,LINE,1),ctext(x+364,496,formula,25,weight=700),
            note(x+35,548,658,status,col,59,21))
    takeaway(657,[('检查瞬时协方差','零相关仍可能相互依赖','知道 u 就能算出第二个槽位的平方特征。'),('检查完整读出','快因素 R² 从 1 跌到 0','换一组坐标也找不回被删掉的 v。'),('白化的严格分界','最慢相关的平方 < 最快相关','等号处两套表示可以打平。')])


def pairs():
    begin(4,'PairSIGReg  ·  式 9、定理 2','两帧放在一起检验，还要留下它们的相关性','左侧逐步收紧可用表示的条件。右侧只画联合检验，另需约束两端各自的均值和协方差。')
    panel(60,178,635,458,'① 三种约束，各能排除什么？')
    for i,(name,desc,sub,col) in enumerate([('白化','均值为零，协方差为单位阵','慢因素的平方仍能通过。',BLUE),('SIGReg','每一帧都服从标准高斯','能排除平方，仍允许非线性变换。',GREEN),('PairSIGReg','要求两帧联合高斯','在定理假设下只剩正交换基。',ORANGE)]):
        y=259+123*i
        add(node(83,y,168,84,name,col,19),text(276,y+31,desc,19,INK,700),text(276,y+66,sub,17,MUTED))
        if i<2:
            add(arrow(166,y+90,166,y+116,MUTED,2))
    panel(715,178,825,458,'② 从随机方向看一对表示','把前后两帧的特征拼起来。投影既能取到当前值，也能取到未来值。')
    chain(746,291,['拼接并居中','随机投影','估计特征函数'],[203,203,203],[BLUE,BLUE,GREEN],gap=76)
    add(arrow(1408,373,1408,433,GREEN,2.5),node(1307,442,202,77,'比较差异',GREEN,19),
        node(746,442,392,77,'高斯参照  ·  方差由投影数据估计',ORANGE,19),arrow(1148,480,1296,480,ORANGE,2.5),
        note(746,555,763,'例如 (u + u′) / √2 的方差为 1 + ρ。把它固定成 1 会抹掉时间信息。',BLUE,53,18))
    takeaway(657,[('联合约束','决定可以保留哪些特征','需要高斯动力学、信息保留等前提。'),('逐维预测','决定这些特征沿哪根轴','相关相同的因素依然可以在块内旋转。'),('训练现实','有限批次只能做近似检验','实测要同时看坐标匹配和完整读出。')])


def results():
    begin(5,'因素恢复  ·  表 2、3、6','六项平均分提高了，哪些因素仍然难读？','每项报告 5 个种子的均值。左表比较整套方法，右侧固定 PairSIGReg，只改预测器。')
    panel(60,178,850,461,'① 三种方法比较 MCC，末列看 AP 的完整读出','稠密列用 dense + SIGReg，AP 列用 AP + PairSIGReg。')
    table(84,280,[223,116,158,137,164],[['任务','BYOL','稠密','AP','AP 完整 R²'],
          ['OU-Spiral','0.819','0.913','0.975','0.962'],['Reacher-hard','0.606','0.562','0.947','0.957'],
          ['Cartpole','0.483','0.563','0.699','0.854'],['MPI3D','0.349','0.314','0.404','0.899'],
          ['Falcor3D','0.858','0.837','0.912','0.938'],['Isaac3D','0.701','0.473','0.729','0.802'],
          ['六项等权','0.636','0.610','0.778','0.902']],42,18,7)
    panel(930,178,610,461,'② Reacher-hard 的配对消融','同一任务，稠密预测改为逐维预测。')
    for j,(label,p,q) in enumerate([('MCC',.555,.947),('完整 R²',.958,.957)]):
        y=300+j*155
        add(text(957,y,label,20,INK,700))
        for k,(name,v,col) in enumerate([('稠密',p,BLUE),('逐维',q,GREEN)]):
            yy=y+33+43*k
            add(ctext(958,yy,name,17,anchor='start'),rect(1015,yy-12,405,24,PANEL2,'none',0,4),
                rect(1015,yy-12,405*v,24,col,'none',0,4),ctext(1445,yy,f'{v:.3f}',19,fill=col,anchor='start',weight=700))
    add(note(955,565,560,'MCC 增加 0.392，完整 R² 减少 0.001。',GREEN,52,18))
    takeaway(658,[('前三项','使用原生时间转移','整体可读性很接近，分轴读数差异很大。'),('后三项','在图像数据中构造样本对','MPI3D 三个版本只算一项。'),('反例  ·  MPI3D','MCC 只有 0.404','两个方向变化太相似，难以分配到各轴。')])


def frozen():
    begin(6,'冻结表征  ·  命题 7、表 4、14、15','同一个编码器，换一种配对方式会怎样？','冻结 I-JEPA 和 V-JEPA。用训练对拟合变换，在独立的 MPI3D 测试场景上评价。')
    chain(60,188,['提取无标签特征对','共用一套白化变换','对称化滞后协方差','沿特征向量重新投影'],[314]*4,[BLUE,BLUE,GREEN,GREEN],gap=74,h=70)
    panel(60,294,757,342,'① 先白化，再按时间旋转  ·  表 14','表 4 配对方式，轴向步长分布不同。数值为 MCC。')
    table(90,399,[178,152,166,191],[['编码器','原始','只白化','再旋转'],['I-JEPA','0.283','0.383','0.909'],['V-JEPA','0.323','0.433','0.893']],49,19)
    add(note(90,561,694,'I-JEPA 的完整 R² 依次为 0.915、0.913、0.913。',GREEN,49,18))
    panel(837,294,703,342,'② 换回表 3 的配对  ·  附录 D.4','同一套变换算法，重新拟合。两轴变化速度接近。')
    table(867,399,[194,231,214],[['配对','轴向滞后相关','I-JEPA MCC'],['表 4','0.896 / 0.716','0.909'],['表 3','0.984 / 0.985','0.633']],49,19)
    add(note(865,561,646,'V-JEPA 的 MCC 同样从 0.893 降到 0.410。',ORANGE,49,18))
    takeaway(657,[('拟合变换','8,784 个无标签对','因素标签用于匹配和评价。'),('检查谱间隙','还要看附近的其他特征','只拉开两个物理变量的速度也可能失败。'),('迁移代价','48.4% → 46.5%','V-JEPA 在 SSv2 上的线性分类准确率。')])


def planning():
    begin(7,'动作规划  ·  式 10、表 5、24','保留动作预测器，给训练多加两项约束','LeWM 仍然用动作序列预测未来。测试时用 CEM 搜索动作，比较预测终点与目标图像的表示。')
    panel(60,178,693,460,'① 哪些地方改了？','蓝色为原有部分，绿色为新增的训练信号。')
    chain(89,287,['帧序列','编码器','动作预测器'],[145,145,211],[BLUE]*3,gap=63,h=64)
    add(arrow(369,359,369,409,GREEN,2.5),node(207,417,324,59,'间隔固定的两帧表示',GREEN,18),
        poly_arrow([(369,476),(369,502),(234,502),(234,532)],GREEN,2.5),
        poly_arrow([(369,476),(369,502),(565,502),(565,532)],GREEN,2.5),
        node(93,541,282,63,'逐维预测损失',GREEN,19),node(399,541,322,63,'PairSIGReg 联合项',GREEN,19))
    panel(773,178,767,460,'② 目标图像规划成功率  ·  表 5','每个训练种子评测 50 回合。前两项各 2 个训练种子，Cube 有 3 个。')
    table(803,294,[184,136,168,218],[['任务','LeWM','加 AP 项','增量 / 百分点'],['Reacher','82%','86%','+4'],['Two-Room','85%','100%','+15'],['Cube','72.7%','78.0%','+5.3']],51,19,2)
    add(note(802,547,708,'扩大到 250 回合后，作者认为 Reacher 差异在噪声范围内。',ORANGE,57,18))
    takeaway(657,[('最清楚的改善','Two-Room 两次都达 50 / 50','结论限于报告的评测设置。'),('指标会分开走','Cube 完整 R² 下降','从 0.973 降到 0.927，成功率却提高。'),('因果边界','正交旋转不改变欧氏距离','联合训练还会影响表征和动作预测。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    for x,angle in [(639,-45),(897,0)]:
        for a,col in [(angle,navy),(angle+90,ORANGE)]:
            u,v=82*math.cos(math.radians(a)), -82*math.sin(math.radians(a))
            add(line(x-u,414-v,x+u,414+v,col,12),circle(x+u,414+v,14,col,col))
        add(circle(x,414,10,WHITE,navy,5))
    add(path('M739 414 H787 M767 395 L787 414 L767 433',navy,8),
        ctext(768,600,'AP-JEPA',110,fill=navy,weight=800))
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
    for i,draw in enumerate([cover,rotation,predictor,subspace,pairs,results,frozen,planning]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
