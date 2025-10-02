import argparse
from pathlib import Path
import logging
from typing import Iterable
import shutil
import json
import pyarrow


fake_stats = {
    "cartesian_so3_dict.cartesian_pose_command": {
        "mean": [
            0.012390337884426117,
            -1.2208375892441836e-06,
            1.145760178565979,
            0.9281866550445557,
            0.2844935357570648,
            0.1485208123922348,
            -0.28820011019706726,
            0.9402478337287903,
            -3.1276676963898353e-06,
            0.47131845355033875,
            -0.06103275343775749,
            0.8539495468139648,
            0.6612126231193542,
            -0.6451558470726013,
            0.13914962112903595,
            0.6380874514579773,
            0.5739784836769104,
            -0.35163483023643494,
            39.67228698730469,
            0.2453220784664154,
            -0.2772856056690216,
            0.815301775932312,
            -0.014938044361770153,
            -0.9842616319656372,
            0.0936540812253952,
            0.9860175251960754,
            -0.020613567903637886,
            -0.05925971269607544,
            4.926341886507535e-12,
            -0.1024215817451477,
            0.6299763917922974,
            -0.03518566116690636,
            0.018327616155147552,
            -0.0970279648900032
        ],
        "std": [
            0.03185978904366493,
            1.17027511237211e-07,
            0.020601099357008934,
            0.06115571781992912,
            0.16862037777900696,
            0.057432834059000015,
            0.17052431404590607,
            0.061615440994501114,
            2.1096298041811679e-07,
            0.0866050273180008,
            0.1456826776266098,
            0.04635745286941528,
            0.23389536142349243,
            0.21081633865833282,
            0.16751395165920258,
            0.2645147144794464,
            0.20396272838115692,
            0.16785943508148193,
            46.51195526123047,
            0.03988882526755333,
            0.037054240703582764,
            0.019583266228437424,
            0.1409796178340912,
            0.014005483128130436,
            0.046521954238414764,
            0.014905150048434734,
            0.13823506236076355,
            0.0671030655503273,
            4.747743309607699e-10,
            0.1336241364479065,
            0.07310978323221207,
            0.028648603707551956,
            0.03393223509192467,
            0.08565031737089157
        ],
        "max": [
            0.13823023438453674,
            -7.586021411043475e-07,
            1.1950629949569702,
            0.9999961853027344,
            0.7476345300674438,
            0.3314239978790283,
            0.17327292263507843,
            1.0,
            -2.455829417158384e-06,
            0.7308997511863708,
            0.32039839029312134,
            1.0890685319900513,
            0.9946872591972351,
            0.0792456790804863,
            0.5964136123657227,
            0.999999463558197,
            0.9277073740959167,
            0.09547079354524612,
            100.0,
            0.3746045231819153,
            -0.14087039232254028,
            0.8647767305374146,
            0.4612695872783661,
            -0.8720009922981262,
            0.23626740276813507,
            0.999999463558197,
            0.4280634820461273,
            0.12744270265102386,
            8.472179757745835e-08,
            0.3850584030151367,
            0.8754271268844604,
            -0.010271948762238026,
            0.08268074691295624,
            0.0006054274272173643
        ],
        "min": [
            -0.0749611184000969,
            -1.54169697452744e-06,
            1.1019468307495117,
            0.658987820148468,
            -0.17101652920246124,
            -0.03899751603603363,
            -0.7501809000968933,
            0.6612326502799988,
            -3.816464413830545e-06,
            0.21980829536914825,
            -0.41408899426460266,
            0.7655198574066162,
            -0.10629995167255402,
            -0.9980536699295044,
            -0.7177597284317017,
            -0.3162339925765991,
            -0.1044594794511795,
            -0.8188859820365906,
            0.0,
            0.09341932088136673,
            -0.38549259305000305,
            0.7429705858230591,
            -0.42025718092918396,
            -0.9999978542327881,
            -0.10264171659946442,
            0.8737174868583679,
            -0.43003255128860474,
            -0.27476030588150024,
            0.0,
            -0.4866655468940735,
            0.41005101799964905,
            -0.08612436056137085,
            -0.00849409494549036,
            -0.2836645245552063
        ]
    },
    "joints_dict.joints_position_command": {
        "mean": [
            -0.03518566116690636,
            0.018327616155147552,
            -0.0970279648900032,
            0.641156017780304,
            -1.3919920921325684,
            0.900194525718689,
            -0.2980864346027374,
            -0.38306528329849243,
            0.015778308734297752,
            -1.1443891525268555,
            1.376198649406433,
            -0.21489030122756958,
            -0.28639963269233704,
            -0.05016839876770973,
            39.67228698730469,
            -0.25716158747673035,
            0.020283540710806847,
            1.2808290719985962,
            1.6016244888305664,
            0.327063649892807,
            0.33726027607917786,
            0.1303315907716751,
            4.926341886507535e-12,
            -0.1024215817451477,
            0.6299763321876526
        ],
        "std": [
            0.028648603707551956,
            0.03393223509192467,
            0.08565031737089157,
            0.06748226284980774,
            0.0886041522026062,
            0.07480257749557495,
            0.18268850445747375,
            0.3443378508090973,
            0.11890659481287003,
            0.133408322930336,
            0.2755648195743561,
            0.09393730759620667,
            0.2232605516910553,
            0.22344203293323517,
            46.51195526123047,
            0.10008637607097626,
            0.07298467308282852,
            0.07815386354923248,
            0.12711083889007568,
            0.08215059340000153,
            0.07653840631246567,
            0.09540598094463348,
            4.747743309607699e-10,
            0.1336241364479065,
            0.07310978323221207
        ],
        "max": [
            -0.010271948762238026,
            0.08268074691295624,
            0.0006054274272173643,
            0.8460981249809265,
            -1.1842249631881714,
            1.084420919418335,
            0.17410801351070404,
            0.5470427870750427,
            0.49267929792404175,
            -0.721636176109314,
            2.022491931915283,
            0.2251826971769333,
            0.5314232707023621,
            0.6486656665802002,
            100.0,
            0.09570341557264328,
            0.30786678194999695,
            1.4899427890777588,
            1.901152491569519,
            0.556913435459137,
            0.5782289505004883,
            0.5241319537162781,
            8.472179757745835e-08,
            0.3850584030151367,
            0.8754271268844604
        ],
        "min": [
            -0.08612436056137085,
            -0.00849409494549036,
            -0.2836645245552063,
            0.4906217157840729,
            -1.5697333812713623,
            0.6277773976325989,
            -0.8485820889472961,
            -1.2812018394470215,
            -0.49267908930778503,
            -1.559352993965149,
            0.33836105465888977,
            -0.746211051940918,
            -0.7799999713897705,
            -0.8944122195243835,
            0.0,
            -0.5569220185279846,
            -0.1401001363992691,
            1.0285978317260742,
            1.1137484312057495,
            0.0695331022143364,
            0.12244978547096252,
            -0.12573233246803284,
            0.0,
            -0.4866655468940735,
            0.41005101799964905
        ]
    },
    "joints_dict.joints_position_state": {
        "mean": [
            -0.034495528787374496,
            0.017895329743623734,
            -0.09261453151702881,
            0.6395307183265686,
            -1.3877906799316406,
            0.8918068408966064,
            -0.28658342361450195,
            -0.38593077659606934,
            0.014491613954305649,
            -1.1465578079223633,
            1.3781780004501343,
            -0.21716149151325226,
            -0.2857247292995453,
            -0.04899253323674202,
            23.515911102294922,
            -0.2604658305644989,
            0.01832943968474865,
            1.279921054840088,
            1.6035470962524414,
            0.32519054412841797,
            0.3372027575969696,
            0.13088427484035492,
            0.31929299235343933,
            -0.10370777547359467,
            0.6039261817932129
        ],
        "std": [
            0.029007475823163986,
            0.03393981605768204,
            0.08526391535997391,
            0.06709560006856918,
            0.08806763589382172,
            0.07370807975530624,
            0.171921506524086,
            0.3463969826698303,
            0.11954356729984283,
            0.13364991545677185,
            0.277927428483963,
            0.09398465603590012,
            0.22353708744049072,
            0.22374559938907623,
            29.854829788208008,
            0.10011856257915497,
            0.07286472618579865,
            0.0780177190899849,
            0.12689051032066345,
            0.08207880705595016,
            0.07649236917495728,
            0.09532307833433151,
            0.00827109906822443,
            0.13168606162071228,
            0.07064659148454666
        ],
        "max": [
            -0.009495041333138943,
            0.0815017819404602,
            0.0011704929638653994,
            0.8401755690574646,
            -1.182240605354309,
            1.0755561590194702,
            0.1476656198501587,
            0.5454016327857971,
            0.4875656068325043,
            -0.7242189049720764,
            2.0223677158355713,
            0.22213523089885712,
            0.5310481190681458,
            0.6506403684616089,
            97.82501220703125,
            0.09058331698179245,
            0.3054664433002472,
            1.4870365858078003,
            1.9003493785858154,
            0.5545320510864258,
            0.577701210975647,
            0.524125337600708,
            0.3423425257205963,
            0.3671240508556366,
            0.843262791633606
        ],
        "min": [
            -0.08542068302631378,
            -0.00866639707237482,
            -0.2837882936000824,
            0.49490728974342346,
            -1.5552035570144653,
            0.623753011226654,
            -0.811149001121521,
            -1.2861689329147339,
            -0.49606361985206604,
            -1.560601830482483,
            0.337787002325058,
            -0.7545893788337708,
            -0.776744544506073,
            -0.8934346437454224,
            0.14163333177566528,
            -0.5582108497619629,
            -0.140452578663826,
            1.0313700437545776,
            1.1184794902801514,
            0.06750966608524323,
            0.12313232570886612,
            -0.1238105297088623,
            0.2785220444202423,
            -0.48150303959846497,
            0.39866936206817627
        ]
    },
    "cartesian_so3_dict.cartesian_pose_state": {
        "mean": [
            0.010633740574121475,
            -1.2272913636479643e-06,
            1.1471840143203735,
            0.934154212474823,
            0.27460500597953796,
            0.14279672503471375,
            -0.2778395116329193,
            0.9453359246253967,
            -3.1400591069541406e-06,
            0.47515788674354553,
            -0.05410340055823326,
            0.8604652881622314,
            0.653744101524353,
            -0.658960223197937,
            0.13735555112361908,
            0.6498515009880066,
            0.5681133270263672,
            -0.3486184775829315,
            23.515911102294922,
            0.2478693574666977,
            -0.2744342088699341,
            0.8172197937965393,
            -0.028535854071378708,
            -0.9864110946655273,
            0.09112662076950073,
            0.9879115223884583,
            -0.03394201770424843,
            -0.057602353394031525,
            0.31929296255111694,
            -0.10370776802301407,
            0.6039261221885681,
            -0.034495528787374496,
            0.017895329743623734,
            -0.09261453151702881
        ],
        "std": [
            0.03043474815785885,
            1.1179297843000313e-07,
            0.02047933079302311,
            0.05515176057815552,
            0.15981321036815643,
            0.054560303688049316,
            0.1613406091928482,
            0.05582185462117195,
            4.020072310595424e-07,
            0.08642122149467468,
            0.139259934425354,
            0.04702159762382507,
            0.22916315495967865,
            0.2000092715024948,
            0.1643231362104416,
            0.25419268012046814,
            0.1999468207359314,
            0.16974420845508575,
            29.854829788208008,
            0.03678181767463684,
            0.03341871500015259,
            0.019685203209519386,
            0.12505602836608887,
            0.01137754786759615,
            0.04591049253940582,
            0.012092513963580132,
            0.12202692776918411,
            0.06727223098278046,
            0.008271099999547005,
            0.13168606162071228,
            0.07064658403396606,
            0.029007475823163986,
            0.03393981605768204,
            0.08526391535997391
        ],
        "max": [
            0.13419325649738312,
            -7.734308269391477e-07,
            1.197488784790039,
            0.9999805688858032,
            0.7230662703514099,
            0.3214057385921478,
            0.1471855640411377,
            1.0,
            1.0003966963267885e-05,
            0.734573245048523,
            0.3042367398738861,
            1.0933611392974854,
            0.9913658499717712,
            0.04849052056670189,
            0.5921857953071594,
            0.9999974370002747,
            0.9328614473342896,
            0.09343308210372925,
            97.82501220703125,
            0.3570128083229065,
            -0.16087745130062103,
            0.8664814233779907,
            0.42611753940582275,
            -0.8882708549499512,
            0.23327329754829407,
            0.9999992251396179,
            0.3908727169036865,
            0.1289159506559372,
            0.3423425257205963,
            0.3671240508556366,
            0.843262791633606,
            -0.009495041333138943,
            0.0815017819404602,
            0.0011704929638653994
        ],
        "min": [
            -0.0711481049656868,
            -1.52769109718065e-06,
            1.1055508852005005,
            0.6867778897285461,
            -0.14540860056877136,
            -0.04346275329589844,
            -0.7250669002532959,
            0.6886784434318542,
            -1.7027316062012687e-05,
            0.23415371775627136,
            -0.3991762697696686,
            0.7804705500602722,
            -0.07425672560930252,
            -0.996625542640686,
            -0.7076944708824158,
            -0.293153315782547,
            -0.08710732311010361,
            -0.8261173367500305,
            0.14163333177566528,
            0.10523805767297745,
            -0.3785460889339447,
            0.7434778213500977,
            -0.3735714554786682,
            -0.9999997615814209,
            -0.09598347544670105,
            0.8910040855407715,
            -0.38252711296081543,
            -0.27039337158203125,
            0.2785220444202423,
            -0.48150303959846497,
            0.39866936206817627,
            -0.08542068302631378,
            -0.00866639707237482,
            -0.2837882936000824
        ]
    },
    "timestamp": {
        "mean": [
            11.21734619140625
        ],
        "std": [
            7.0262885093688965
        ],
        "max": [
            34.66666793823242
        ],
        "min": [
            0.0
        ]
    },
    "frame_index": {
        "mean": [
            336.5201416015625
        ],
        "std": [
            210.78863525390625
        ],
        "max": [
            1040.0
        ],
        "min": [
            0.0
        ]
    },
    "episode_index": {
        "mean": [
            49.7393913269043
        ],
        "std": [
            28.83026695251465
        ],
        "max": [
            99.0
        ],
        "min": [
            0.0
        ]
    },
    "index": {
        "mean": [
            32265.021484375
        ],
        "std": [
            18628.505859375
        ],
        "max": [
            64530.0
        ],
        "min": [
            0.0
        ]
    },
    "task_index": {
        "mean": [
            0.0,
            8.23425006866455
        ],
        "std": [
            0.0,
            4.329324245452881
        ],
        "max": [
            0.0,
            16.0
        ],
        "min": [
            0.0,
            1.0
        ]
    },
    "sub_task_index": {
        "mean": [
            44.51138687133789,
            44.51139831542969
        ],
        "std": [
            29.188735961914062,
            29.188743591308594
        ],
        "max": [
            159.0,
            159.0
        ],
        "min": [
            0.0,
            0.0
        ]
    }
}

def configure_logger(verbosity: int) -> logging.Logger:
    logger = logging.getLogger("s0_lerobot_2_new")
    logger.setLevel(logging.DEBUG if verbosity > 0 else logging.INFO)
    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if verbosity > 0 else logging.INFO)
    formatter = logging.Formatter("%(asctime)s - [%(levelname)s] - %(message)s")
    handler.setFormatter(formatter)
    if not logger.handlers:
        logger.addHandler(handler)
    return logger

def discover_subdatasets(
    root_dir: Path,
    include_files: bool = False,
) -> list[Path]:
    if not root_dir.exists() or not root_dir.is_dir():
        raise FileNotFoundError(f"root_dir 不存在或不是目录: {root_dir}")

    children: Iterable[Path] = root_dir.iterdir()
    subdatasets: list[Path] = []
    for child in sorted(children):
        if child.is_dir():
            subdatasets.append(child)
        elif include_files and child.is_file():
            subdatasets.append(child)
    return subdatasets

def read_parquet_file(path: Path) -> dict:
    with path.open("rb") as f:
        try:
            # 局部导入，避免修改全局依赖
            import pyarrow.parquet as pq
            table = pq.read_table(f)
            data = table.to_pydict()
            # 打印基础信息与首行样例（如有）
            num_rows = table.num_rows
            num_cols = table.num_columns
            col_names = table.column_names
            print(f"[read_parquet_file] file={path}, rows={num_rows}, cols={num_cols}")
            print(f"[read_parquet_file] columns={col_names}")
            if num_rows > 0:
                first_row = {name: (data.get(name, [None])[0] if isinstance(data.get(name, None), list) and len(data[name]) > 0 else None) for name in col_names}
                print(f"[read_parquet_file] first_row_sample={first_row}")
            return data
        except Exception as e:
            print(f"[read_parquet_file] 读取失败: {path} -> {e}")
            return {}

def _remove_features_column_from_parquet(parquet_path: Path, logger: logging.Logger, dry_run: bool) -> bool:
    """移除 parquet 中一些不需要的列；返回是否发生修改。"""
    keep_list = [
        "images_dict.head.rgb",
        "images_dict.left.rgb",
        "images_dict.right.rgb",
        "joints_dict.joints_position_command",
        "joints_dict.joints_position_state",
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
        "cartesian_so3_dict.cartesian_pose_state",
        "cartesian_so3_dict.cartesian_pose_command",
        "sub_task_index"
    ]
    try:
        import pyarrow.parquet as pq
        table = pq.read_table(parquet_path)
        column_names: list[str] = table.column_names
        cols_to_remove = [c for c in column_names if c not in keep_list]
        if not cols_to_remove:
            return False
        if dry_run:
            logger.info(f"dry-run: 将从 {parquet_path.name} 移除列 {cols_to_remove}")
            return True
        kept_cols = [c for c in column_names if c not in cols_to_remove]
        new_table = table.select(kept_cols)
        pq.write_table(new_table, parquet_path)
        logger.info(f"已从 {parquet_path.name} 移除列 {cols_to_remove}")
        return True
    except Exception as e:
        logger.exception(f"处理 parquet 失败 {parquet_path}: {e}")
        return False

def _expand_task_index_to_two(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
) -> bool:
    """
    将 task_index 由标量或长度1的列表，转换为长度2的列表 [v, v]。
    如果已是长度2则跳过。
    返回是否发生修改。
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        col_name = "task_index"
        if col_name not in table.column_names:
            return False
        col = table[col_name]
        pylist = col.to_pylist()
        new_pylist = []
        changed = False
        for v in pylist:
            if isinstance(v, list):
                if len(v) == 2:
                    new_pylist.append(v)
                elif len(v) == 1:
                    new_pylist.append([v[0], v[0]])
                    changed = True
                else:
                    # 意外长度，保留不变
                    new_pylist.append(v)
            else:
                # 标量 -> [v, v]
                new_pylist.append([v, v])
                changed = True
        if not changed:
            return False
        if dry_run:
            logger.info(f"dry-run: 将在 {parquet_path.name} 中将 task_index 扩展为长度2")
            return True
        new_arr = pa.array(new_pylist, type=pa.list_(pa.int64()))
        cols = []
        for name in table.column_names:
            if name == col_name:
                cols.append(new_arr)
            else:
                cols.append(table[name])
        new_table = pa.table(cols, names=table.column_names)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"扩展 task_index 失败: {parquet_path} -> {e}")
        return False

def _add_sub_task_index(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
) -> bool:
    """
    新增/更新 sub_task_index 列：长度为2的 int64 列表，
    [frame_index, (episode_length - 1 - frame_index)].
    frame_index 优先取列 'frame_index'，否则退化到 'index' 或按行号。
    返回是否发生修改。
    """
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)

        n = table.num_rows
        # 选择参考索引列
        base_col_name = None
        if 'frame_index' in table.column_names:
            base_col_name = 'frame_index'
        elif 'index' in table.column_names:
            base_col_name = 'index'

        def _extract_scalar(v):
            if isinstance(v, list):
                return int(v[0]) if v else 0
            try:
                return int(v)
            except Exception:
                return 0

        if base_col_name is not None:
            base_vals = [
                _extract_scalar(v) for v in table[base_col_name].to_pylist()
            ]
        else:
            base_vals = list(range(n))

        computed = [[fi, (n - 1 - fi)] for fi in base_vals]

        existing = None
        if 'sub_task_index' in table.column_names:
            existing = table['sub_task_index'].to_pylist()

        if existing == computed:
            return False

        if dry_run:
            logger.info(f"dry-run: 将在 {parquet_path.name} 中新增/更新 sub_task_index 列")
            return True

        new_arr = pa.array(computed, type=pa.list_(pa.int64()))
        cols = []
        names = []
        replaced = False
        for name in table.column_names:
            if name == 'sub_task_index':
                cols.append(new_arr)
                names.append(name)
                replaced = True
            else:
                cols.append(table[name])
                names.append(name)
        if not replaced:
            cols.append(new_arr)
            names.append('sub_task_index')
        new_table = pa.table(cols, names=names)
        tmp_path = parquet_path.with_suffix('.parquet.tmp')
        pq.write_table(new_table, tmp_path)
        tmp_path.replace(parquet_path)
        return True
    except Exception as e:
        logger.exception(f"新增/更新 sub_task_index 失败: {parquet_path} -> {e}")
        return False

def _expand_vec20_to_vec34_cartesian(vec: list | None) -> list | None:
    if vec is None:
        return None
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    else:
        vec = list(vec)
    if len(vec) == 34:
        return vec
    if len(vec) != 20:
        return vec
    # padding 9 + original 20 + padding 5
    return [0.0] * 9 + vec + [0.0] * 5

def _pad_cartesian_columns_in_parquet(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
    columns: list[str] | None = None,
) -> bool:
    if columns is None:
        columns = [
            "cartesian_so3_dict.cartesian_pose_state",
            "cartesian_so3_dict.cartesian_pose_command",
        ]
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        changed = False
        new_columns = []
        for name in table.column_names:
            if name in columns:
                col = table[name]
                pylist = col.to_pylist()
                new_pylist = []
                any_row_changed = False
                for row in pylist:
                    new_row = _expand_vec20_to_vec34_cartesian(row)
                    if new_row is not row and new_row != row:
                        any_row_changed = True
                    new_pylist.append(new_row)
                if any_row_changed:
                    changed = True
                    arr = pa.array(new_pylist, type=pa.list_(pa.float64()))
                    new_columns.append(arr)
                else:
                    new_columns.append(col)
            else:
                new_columns.append(table[name])
        if changed:
            if dry_run:
                logger.info(f"dry-run: 将在 {parquet_path.name} 中将 cartesian 列 padding 到 34 维")
                return True
            new_table = pa.table(new_columns, names=table.column_names)
            tmp_path = parquet_path.with_suffix('.parquet.tmp')
            pq.write_table(new_table, tmp_path)
            tmp_path.replace(parquet_path)
        return changed
    except Exception as e:
        logger.exception(f"padding cartesian 列失败: {parquet_path} -> {e}")
        return False

def _expand_vec24_to_vec25_cartesian(vec: list | None) -> list | None:
    if vec is None:
        return None
    if hasattr(vec, "tolist"):
        vec = vec.tolist()
    else:
        vec = list(vec)
    if len(vec) == 25:
        return vec
    if len(vec) != 24:
        return vec
    # padding 1 + original 24
    return [0.0] * 1 + vec

def _pad_joint_columns_in_parquet(
    parquet_path: Path,
    logger: logging.Logger,
    dry_run: bool,
    columns: list[str] | None = None,
) -> bool:
    if columns is None:
        columns = [
            "joints_dict.joints_position_state",
            "joints_dict.joints_position_command",
        ]
    try:
        import pyarrow.parquet as pq
        import pyarrow as pa
        table = pq.read_table(parquet_path)
        changed = False
        new_columns = []
        for name in table.column_names:
            if name in columns:
                col = table[name]
                pylist = col.to_pylist()
                new_pylist = []
                any_row_changed = False
                for row in pylist:
                    new_row = _expand_vec24_to_vec25_cartesian(row)
                    if new_row is not row and new_row != row:
                        any_row_changed = True
                    new_pylist.append(new_row)
                if any_row_changed:
                    changed = True
                    arr = pa.array(new_pylist, type=pa.list_(pa.float64()))
                    new_columns.append(arr)
                else:
                    new_columns.append(col)
            else:
                new_columns.append(table[name])
        if changed:
            if dry_run:
                logger.info(f"dry-run: 将在 {parquet_path.name} 中将 joints 列 padding 到 25 维")
                return True
            new_table = pa.table(new_columns, names=table.column_names)
            tmp_path = parquet_path.with_suffix('.parquet.tmp')
            pq.write_table(new_table, tmp_path)
            tmp_path.replace(parquet_path)
        return changed
    except Exception as e:
        logger.exception(f"padding joints 列失败: {parquet_path} -> {e}")
        return False

def convert_one_subdataset(sub_path: Path, dry_run: bool, logger: logging.Logger, inspect_index: int | None = None) -> None:
    logger.info(f"****************开始处理子数据集: {sub_path}****************")
    if dry_run:
        logger.info(f"dry-run: 预览模式 -> {sub_path}")
    
    if sub_path.is_dir():
        # 若不存在 lerobot_so3_data_30hz，则创建并移动子目录下所有内容进去
        target_dir = sub_path / "lerobot_so3_data_30hz"
        if not target_dir.exists():
            logger.info("未发现 lerobot_so3_data_30hz，正在创建并迁移内容...")
            if not dry_run:
                target_dir.mkdir(parents=True, exist_ok=True)
                moved = 0
                for child in sorted(sub_path.iterdir()):
                    if child.name == target_dir.name:
                        continue
                    try:
                        shutil.move(str(child), str(target_dir / child.name))
                        moved += 1
                    except Exception as move_exc:
                        logger.exception(f"移动失败: {child} -> {target_dir / child.name}: {move_exc}")
                logger.info(f"已迁移 {moved} 个条目至 {target_dir}")
            else:
                logger.info("dry-run: 将创建 lerobot_so3_data_30hz 并移动所有顶层文件/文件夹")
        else:
            logger.info("已存在 lerobot_so3_data_30hz，跳过创建与迁移")

        # 规范化 info.json：按示例的顶层键顺序重排，并以4空格缩进写回
        meta_dir = target_dir / "meta"
        # 清理 meta 目录中除白名单外的多余文件/目录（支持 dry-run）
        try:
            allowed_meta_files = {"episodes.jsonl", "info.json", "tasks.jsonl"}
            for path in meta_dir.iterdir():
                if path.name in allowed_meta_files:
                    continue
                if dry_run:
                    logger.info(f"dry-run: 将删除 {path}")
                else:
                    try:
                        if path.is_file() or path.is_symlink():
                            path.unlink()
                        else:
                            shutil.rmtree(path)
                        logger.info(f"已删除 {path}")
                    except Exception as del_exc:
                        logger.exception(f"删除 {path} 失败: {del_exc}")
        except FileNotFoundError:
            logger.warning(f"meta 目录不存在: {meta_dir}")

        tasks_path = meta_dir / "tasks.jsonl"
        if tasks_path.exists():
            with tasks_path.open("r", encoding="utf-8") as rf:
                lines = rf.readlines()
            updated: list[dict] = []
            changed_count = 0
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception as e:
                    logger.warning(f"跳过无法解析的行: {e} -> {line[:120]}")
                    continue
                task_val = obj.get("task")
                if isinstance(task_val, list):
                    if len(task_val) >= 2:
                        new_task = task_val[1]
                    elif len(task_val) == 1:
                        new_task = task_val[0]
                        logger.warning("task 列表长度为 1，回退取 task[0]")
                    else:
                        new_task = ""
                        logger.warning("task 列表为空，置为空字符串")
                    if task_val != new_task:
                        obj["task"] = new_task
                        changed_count += 1
                updated.append(obj)
            if dry_run:
                logger.info(f"dry-run: tasks.jsonl 共 {len(updated)} 条，计划更新 {changed_count} 条（仅当 task 为列表时取 task[1]）")
            else:
                with tasks_path.open("w", encoding="utf-8") as wf:
                    for obj in updated:
                        wf.write(json.dumps(obj, ensure_ascii=False) + "\n")
                logger.info(f"已写回 tasks.jsonl，共 {len(updated)} 条，更新 {changed_count} 条")
        
        # 添加假的stats.json
        stats_path = meta_dir / "stats.json"
        with stats_path.open("w", encoding="utf-8") as wf:
            json.dump(fake_stats, wf, ensure_ascii=False, indent=4)
        logger.info(f"已写回 stats.json，共 {len(fake_stats)} 条")
        
        info_path = meta_dir / "info.json"
        if info_path.exists():
            try:
                with info_path.open("r", encoding="utf-8") as rf:
                    info_obj = json.load(rf)
                # 强制设置 robot_type 为 Astribot S0
                current_robot_type = info_obj.get("robot_type")
                if current_robot_type != "Astribot S0":
                    if dry_run:
                        logger.info(f"dry-run: 将 robot_type 从 {current_robot_type!r} 设置为 'Astribot S0'")
                    else:
                        info_obj["robot_type"] = "Astribot S0"
                # 从 features 中移除 prompt；并调整 joints 字段的 shape 与 names
                feats = info_obj.get("features")
                keep_feats_list = ["images_dict.head.rgb", "images_dict.left.rgb", "images_dict.right.rgb",
                    "joints_dict.joints_position_command", "joints_dict.joints_position_state",
                    "cartesian_so3_dict.cartesian_pose_state", "cartesian_so3_dict.cartesian_pose_command",
                    "sub_task_index", "timestamp", "frame_index", "episode_index", "index",
                    "task_index", ]
                if isinstance(feats, dict):
                    remove_keys = [feat for feat in list(feats.keys()) if feat not in keep_feats_list]
                    for feat in remove_keys:
                        if dry_run:
                            logger.info(f"dry-run: 将从 features 中移除 '{feat}'")
                        else:
                            feats.pop(feat, None)

                    # cartesian_so3_dict.cartesian_pose_state -> shape: [34], names: 指定列表
                    cart_state_key = "cartesian_so3_dict.cartesian_pose_state"
                    if cart_state_key in feats and isinstance(feats[cart_state_key], dict):
                        new_cart_state_names = [
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "torso_padding_4",
                            "torso_padding_5",
                            "torso_padding_6",
                            "torso_padding_7",
                            "torso_padding_8",
                            "left_arm_state_0",
                            "left_arm_state_1",
                            "left_arm_state_2",
                            "left_arm_state_3",
                            "left_arm_state_4",
                            "left_arm_state_5",
                            "left_arm_state_6",
                            "left_arm_state_7",
                            "left_arm_state_8",
                            "left_gripper_state_0",
                            "right_arm_state_0",
                            "right_arm_state_1",
                            "right_arm_state_2",
                            "right_arm_state_3",
                            "right_arm_state_4",
                            "right_arm_state_5",
                            "right_arm_state_6",
                            "right_arm_state_7",
                            "right_arm_state_8",
                            "right_gripper_state_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                            "chassis_padding_x",
                            "chassis_padding_y",
                            "chassis_padding_yaw",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['cartesian_so3_dict.cartesian_pose_state'] 的 shape->[34], names 为指定列表")
                        else:
                            feats[cart_state_key]["dtype"] = "float64"
                            feats[cart_state_key]["shape"] = [34]
                            feats[cart_state_key]["names"] = new_cart_state_names

                    # cartesian_so3_dict.cartesian_pose_command -> shape: [34], names: 指定列表
                    cart_cmd_key = "cartesian_so3_dict.cartesian_pose_command"
                    if cart_cmd_key in feats and isinstance(feats[cart_cmd_key], dict):
                        new_cart_cmd_names = [
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "torso_padding_4",
                            "torso_padding_5",
                            "torso_padding_6",
                            "torso_padding_7",
                            "torso_padding_8",
                            "left_arm_action_0",
                            "left_arm_action_1",
                            "left_arm_action_2",
                            "left_arm_action_3",
                            "left_arm_action_4",
                            "left_arm_action_5",
                            "left_arm_action_6",
                            "left_arm_action_7",
                            "left_arm_action_8",
                            "left_gripper_action_0",
                            "right_arm_action_0",
                            "right_arm_action_1",
                            "right_arm_action_2",
                            "right_arm_action_3",
                            "right_arm_action_4",
                            "right_arm_action_5",
                            "right_arm_action_6",
                            "right_arm_action_7",
                            "right_arm_action_8",
                            "right_gripper_action_0",
                            "head_padding_yaw",
                            "head_padding_pitch",
                            "chassis_padding_x",
                            "chassis_padding_y",
                            "chassis_padding_yaw",
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['cartesian_so3_dict.cartesian_pose_command'] 的 shape->[34], names 为指定列表")
                        else:
                            feats[cart_cmd_key]["dtype"] = "float64"
                            feats[cart_cmd_key]["shape"] = [34]
                            feats[cart_cmd_key]["names"] = new_cart_cmd_names

                    # joints_dict.joints_position_state -> shape: [25], names: 指定列表
                    joints_state_key = "joints_dict.joints_position_state"
                    if joints_state_key in feats and isinstance(feats[joints_state_key], dict):
                        new_joints_state_names = [
                            "chassis_padding_0",
                            "chassis_padding_1",
                            "chassis_padding_2",
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "left_arm_state_0",
                            "left_arm_state_1",
                            "left_arm_state_2",
                            "left_arm_state_3",
                            "left_arm_state_4",
                            "left_arm_state_5",
                            "left_arm_state_6",
                            "left_gripper_state_0",
                            "right_arm_state_0",
                            "right_arm_state_1",
                            "right_arm_state_2",
                            "right_arm_state_3",
                            "right_arm_state_4",
                            "right_arm_state_5",
                            "right_arm_state_6",
                            "right_gripper_state_0",
                            "head_padding_yaw",
                            "head_padding_pitch"
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['joints_dict.joints_position_state'] 的 shape->[25], names 为指定列表")
                        else:
                            feats[joints_state_key]["dtype"] = "float64"
                            feats[joints_state_key]["shape"] = [25]
                            feats[joints_state_key]["names"] = new_joints_state_names
                    
                    # joints_dict.joints_position_command -> shape: [25], names: 指定列表
                    joints_cmd_key = "joints_dict.joints_position_command"
                    if joints_cmd_key in feats and isinstance(feats[joints_cmd_key], dict):
                        new_joints_cmd_names = [
                            "chassis_padding_0",
                            "chassis_padding_1",
                            "chassis_padding_2",
                            "torso_padding_0",
                            "torso_padding_1",
                            "torso_padding_2",
                            "torso_padding_3",
                            "left_arm_action_0",
                            "left_arm_action_1",
                            "left_arm_action_2",
                            "left_arm_action_3",
                            "left_arm_action_4",
                            "left_arm_action_5",
                            "left_arm_action_6",
                            "left_gripper_action_0",
                            "right_arm_action_0",
                            "right_arm_action_1",
                            "right_arm_action_2",
                            "right_arm_action_3",
                            "right_arm_action_4",
                            "right_arm_action_5",
                            "right_arm_action_6",
                            "right_gripper_action_0",
                            "head_padding_yaw",
                            "head_padding_pitch"
                        ]
                        if dry_run:
                            logger.info("dry-run: 将更新 features['joints_dict.joints_position_command'] 的 shape->[25], names 为指定列表")
                        else:
                            feats[joints_cmd_key]["dtype"] = "float64"
                            feats[joints_cmd_key]["shape"] = [25]
                            feats[joints_cmd_key]["names"] = new_joints_cmd_names
                    
                    # task_index -> shape: [2], names: [coarse_instruction, fine_instruction]
                    task_key = "task_index"
                    if task_key in feats and isinstance(feats[task_key], dict):
                        if dry_run:
                            logger.info("dry-run: 将更新 features['task_index'] 的 shape->[2], names=['coarse_instruction','fine_instruction']")
                        else:
                            feats[task_key]["dtype"] = "int64"
                            feats[task_key]["shape"] = [2]
                            feats[task_key]["names"] = [
                                "coarse_instruction",
                                "fine_instruction",
                            ]
                    else:
                        if dry_run:
                            logger.info("dry-run: 将新增 features['task_index'] 并设置 shape->[2], names 指定")
                        else:
                            feats[task_key] = {
                                "dtype": "int64",
                                "shape": [2],
                                "names": [
                                    "coarse_instruction",
                                    "fine_instruction",
                                ],
                            }

                    # 新增/更新 sub_task_index -> shape: [2], names: [sub_task_start, sub_task_end]
                    sub_task_key = "sub_task_index"
                    if sub_task_key in feats and isinstance(feats[sub_task_key], dict):
                        if dry_run:
                            logger.info("dry-run: 将更新 features['sub_task_index'] 的 shape->[2], names=['sub_task_start','sub_task_end']")
                        else:
                            feats[sub_task_key]["dtype"] = "int64"
                            feats[sub_task_key]["shape"] = [2]
                            feats[sub_task_key]["names"] = [
                                "sub_task_start",
                                "sub_task_end",
                            ]
                    else:
                        if dry_run:
                            logger.info("dry-run: 将新增 features['sub_task_index'] 并设置 shape->[2], names 指定")
                        else:
                            feats[sub_task_key] = {
                                "dtype": "int64",
                                "shape": [2],
                                "names": [
                                    "sub_task_start",
                                    "sub_task_end",
                                ],
                            }
                desired_order = [
                    "codebase_version",
                    "robot_type",
                    "total_episodes",
                    "total_frames",
                    "total_tasks",
                    "total_videos",
                    "total_chunks",
                    "chunks_size",
                    "fps",
                    "splits",
                    "data_path",
                    "video_path",
                    "features",
                ]
                ordered = {}
                for k in desired_order:
                    if k in info_obj:
                        ordered[k] = info_obj[k]
                for k, v in info_obj.items():
                    if k not in ordered:
                        ordered[k] = v
                # 仅当顺序或结构不同才写回
                need_write = list(info_obj.keys()) != list(ordered.keys())
                if need_write:
                    if dry_run:
                        logger.info(f"dry-run: 将按4空格缩进与目标顺序写回 {info_path}")
                    else:
                        with info_path.open("w", encoding="utf-8") as wf:
                            json.dump(ordered, wf, ensure_ascii=False, indent=4)
                        logger.info(f"已规范化文件: {info_path}")
                else:
                    # 即使顺序一致，也确保缩进为4空格（可能之前是紧凑或其它缩进）
                    if dry_run:
                        logger.info(f"dry-run: 将统一缩进为4空格 -> {info_path}")
                    else:
                        with info_path.open("w", encoding="utf-8") as wf:
                            json.dump(ordered, wf, ensure_ascii=False, indent=4)
                        logger.info(f"已统一缩进: {info_path}")
            except Exception as e:
                logger.exception(f"规范化 info.json 失败: {info_path} -> {e}")
        else:
            logger.warning(f"未找到 info.json，跳过: {info_path}")

        videos_path = target_dir / "videos"
        keep_vedio_list = ["images_dict.head.rgb", "images_dict.left.rgb", "images_dict.right.rgb"]
        for video_path in videos_path.iterdir():
            for video_file in video_path.iterdir():
                if video_file.name not in keep_vedio_list:
                    if dry_run:
                        logger.info(f"dry-run: 将删除 {video_file}")
                    else:
                        shutil.rmtree(video_file)
                        logger.info(f"已删除 {video_file}")

        # 预览每个 chunk 下的 episode_000000.parquet
        data_dir = target_dir / "data"
        if data_dir.exists():
            # 对该数据集下所有 episode_*.parquet 执行移除 'prompt'
            total_files = 0
            changed_files = 0
            for ep_path in sorted(data_dir.glob("chunk-*/episode_*.parquet")):
                total_files += 1
                changed = False
                if _remove_features_column_from_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _expand_task_index_to_two(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _add_sub_task_index(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _pad_cartesian_columns_in_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if _pad_joint_columns_in_parquet(ep_path, logger, dry_run=dry_run):
                    changed = True
                if changed:
                    changed_files += 1
            logger.info(f"'prompt' 列处理完成：{changed_files}/{total_files} 个文件需要修改")
        else:
            logger.warning(f"未找到数据目录: {data_dir}")

    logger.info(f"完成子数据集处理: {sub_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "批量遍历 astribot s0 旧版 LeRobot 数据集的子数据集，并为 v1->v2 转换做准备。"
        )
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path("/home/xavierzeng/workspace/mnt/data/pi_lerobot_s0"),
        help="包含多个子数据集的根目录",
    )
    parser.add_argument(
        "--include-files",
        action="store_true",
        help="将根目录下的文件也视为子数据集（默认仅目录）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览将被处理的子数据集，不执行具体转换",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="增加日志详细程度（可叠加，例如 -vv）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="调试模式：仅处理第一个子数据集",
    )
    parser.add_argument(
        "--inspect-index",
        type=int,
        default=None,
        help="在预览示例文件中打印该帧索引的 joints/cartesian 值",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = configure_logger(args.verbose)

    logger.info(f"根目录: {args.root_dir}")
    subdatasets = discover_subdatasets(args.root_dir, include_files=args.include_files)
    if not subdatasets:
        logger.warning("未发现任何子数据集")
        return

    logger.info(f"发现 {len(subdatasets)} 个子数据集")

    if args.debug and subdatasets:
        logger.info(f"debug 模式：仅处理第一个子数据集 -> {subdatasets[0].name}")
        subdatasets = subdatasets[:1]
    for idx, sub_path in enumerate(subdatasets, start=1):
        logger.info(f"[{idx}/{len(subdatasets)}] -> {sub_path.name}")
        try:
            convert_one_subdataset(sub_path=sub_path, dry_run=args.dry_run, logger=logger, inspect_index=args.inspect_index)
        except Exception as exc:
            logger.exception(f"处理子数据集失败: {sub_path} -> {exc}")

if __name__ == "__main__":
    main()