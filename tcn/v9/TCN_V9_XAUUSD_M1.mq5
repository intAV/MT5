//+------------------------------------------------------------------+
//| TCN_V9_XAUUSD_M1.mq5                                             |
//| V9 纯波动率/活跃度预测器 2026 历史回测 EA                        |
//| 模型：ONNX（CPU only），输出 [active_prob, vol_mult]             |
//| 特征：由 tcn\v9\export_mt5_v9.py 预先逐根计算                     |
//+------------------------------------------------------------------+
#property copyright "TCN V9_VOL XAUUSDm M1"
#property version   "2.00"
#property description "V9 Volatility/Activity Predictor ONNX (CPU only). Outputs [active_prob, vol_mult]"
#property tester_file "tcn_v9_features.bin"

#include <Trade\Trade.mqh>

#resource "tcn_v9_xauusd_m1.onnx" as uchar ExtModel[]

#define FEAT_FILE   "tcn_v9_features.bin"
#define FEAT_MAGIC  20260009
#define N_OUT       2

input group "=== 波动率/活跃度过滤 ==="
input double InpActiveThreshold = 0.55;   // 活跃概率阈值（>= 该值视为高波突破期）
input bool   InpEnableBreakout  = false;  // false=只输出活跃度信号文件；true=启用通道突破过滤测试下单
input int    InpBreakoutBars    = 60;     // 突破回看 M1 根数（仅 EnableBreakout=true 时有效）

input group "=== 出场与波动率定仓（仅 EnableBreakout=true 时有效）==="
input double InpTP_ATR          = 6.0;    // 止盈 = ATR(60) × 倍数
input double InpSL_ATR          = 6.0;    // 止损 = ATR(60) × 倍数
input int    InpMaxHoldBars     = 120;    // 最长持有 M1 根数
input double InpLots            = 0.10;   // 固定手数（InpRiskPercent=0 时使用）
input double InpRiskPercent     = 0.0;    // >0：按止损亏损 = 净值 × % 计算手数（并可用 vol_mult 缩放）
input bool   InpScaleByVolMult  = true;   // true：手数按 1/vol_mult 反比缩放，维持目标波动风险恒定
input ulong  InpMagic           = 20260009;

input group "=== 日志（写到 终端\\Common\\Files）==="
input bool   InpLogSignals      = true;   // 每根 K 线预测 → tcn_v9_vol_signals_2026.csv
input bool   InpLogTrades       = true;   // 逐笔交易 → tcn_v9_trades_2026.csv

CTrade   trade;
long     g_onnx = INVALID_HANDLE;
int      g_n = 0, g_L = 0, g_ng = 0;
long     g_time[];
int      g_flag[];
double   g_atr[];
float    g_xg[];
datetime g_last_bar = 0;
int      g_sig = INVALID_HANDLE;
int      g_pred_count = 0, g_missing = 0, g_signals = 0;

//+------------------------------------------------------------------+
bool LoadFeatures()
{
   int h = FileOpen(FEAT_FILE, FILE_READ | FILE_BIN);
   if(h == INVALID_HANDLE)
   {
      PrintFormat("打不开特征文件 %s（error %d）。请先运行 tcn\\v9\\run_export_mt5.bat。", FEAT_FILE, GetLastError());
      return false;
   }
   int magic = FileReadInteger(h, INT_VALUE);
   int ver   = FileReadInteger(h, INT_VALUE);
   g_n  = FileReadInteger(h, INT_VALUE);
   g_L  = FileReadInteger(h, INT_VALUE);
   g_ng = FileReadInteger(h, INT_VALUE);
   if(magic != FEAT_MAGIC || ver != 1 || g_n <= 0 || g_L <= 0 || g_ng <= 0)
   {
      PrintFormat("特征文件格式不对：magic=%d ver=%d n=%d L=%d ng=%d", magic, ver, g_n, g_L, g_ng);
      FileClose(h);
      return false;
   }
   bool ok = true;
   ok = ok && (ArrayResize(g_time, g_n) == g_n) && (FileReadArray(h, g_time, 0, g_n) == (uint)g_n);
   ok = ok && (ArrayResize(g_flag, g_n) == g_n) && (FileReadArray(h, g_flag, 0, g_n) == (uint)g_n);
   ok = ok && (ArrayResize(g_atr,  g_n) == g_n) && (FileReadArray(h, g_atr,  0, g_n) == (uint)g_n);
   ok = ok && (ArrayResize(g_xg, g_n * g_ng) == g_n * g_ng) && (FileReadArray(h, g_xg, 0, g_n * g_ng) == (uint)(g_n * g_ng));
   FileClose(h);
   if(!ok) { Print("特征文件读取不完整。"); return false; }
   int active_bars = 0;
   for(int i = 0; i < g_n; i++) active_bars += g_flag[i];
   PrintFormat("特征已加载：%d 行（测试期 %d 根）| 序列 %d | 特征 %d", g_n, active_bars, g_L, g_ng);
   return true;
}

int FindRow(const long t)
{
   int lo = 0, hi = g_n - 1;
   while(lo <= hi)
   {
      int mid = (lo + hi) / 2;
      if(g_time[mid] == t) return mid;
      if(g_time[mid] < t) lo = mid + 1;
      else hi = mid - 1;
   }
   return -1;
}

//+------------------------------------------------------------------+
int OnInit()
{
   if(_Period != PERIOD_M1)
      Print("提示：V9 按 M1 训练，请在 M1 周期运行。");
   if(!LoadFeatures())
      return INIT_FAILED;

   g_onnx = OnnxCreateFromBuffer(ExtModel, ONNX_USE_CPU_ONLY);
   if(g_onnx == INVALID_HANDLE)
   {
      PrintFormat("OnnxCreateFromBuffer 失败, error %d", GetLastError());
      return INIT_FAILED;
   }
   long s_g[3], s_o[2];
   s_g[0] = 1; s_g[1] = g_L; s_g[2] = g_ng;
   s_o[0] = 1; s_o[1] = N_OUT;
   if(!OnnxSetInputShape(g_onnx, 0, s_g) || !OnnxSetOutputShape(g_onnx, 0, s_o))
   {
      PrintFormat("OnnxSetShape 失败, error %d", GetLastError());
      return INIT_FAILED;
   }

   trade.SetExpertMagicNumber(InpMagic);
   trade.SetTypeFillingBySymbol(_Symbol);

   if(InpLogSignals)
   {
      g_sig = FileOpen("tcn_v9_vol_signals_2026.csv", FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
      if(g_sig != INVALID_HANDLE)
         FileWrite(g_sig, "time", "active_prob", "vol_mult", "atr", "state");
   }
   PrintFormat("TCN V9_VOL 加载成功 | 活跃阈值 %.2f | 演示下单=%s", InpActiveThreshold, InpEnableBreakout ? "ON" : "OFF");
   return INIT_SUCCEEDED;
}

bool Predict(const int k, vectorf &out)
{
   if(k - g_L + 1 < 0) return false;
   matrixf xg;
   xg.Init(g_L, g_ng);
   for(int r = 0; r < g_L; r++)
   {
      int row = k - g_L + 1 + r;
      int og = row * g_ng;
      for(int j = 0; j < g_ng; j++) xg[r][j] = g_xg[og + j];
   }
   out.Init(N_OUT);
   if(!OnnxRun(g_onnx, ONNX_NO_CONVERSION | ONNX_USE_CPU_ONLY, xg, out))
   {
      PrintFormat("OnnxRun 失败, error %d", GetLastError());
      return false;
   }
   return true;
}

bool ManagePosition()
{
   bool has_pos = false;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol) continue;
      if((ulong)PositionGetInteger(POSITION_MAGIC) != InpMagic) continue;
      datetime opened = (datetime)PositionGetInteger(POSITION_TIME);
      int held = iBarShift(_Symbol, PERIOD_M1, opened, false);
      if(held >= InpMaxHoldBars)
      {
         if(!trade.PositionClose(ticket)) has_pos = true;
      }
      else has_pos = true;
   }
   return has_pos;
}

double CalcLots(const double sl_dist, const double vol_mult)
{
   double vmin = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double vmax = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   double lots = InpLots;
   if(InpRiskPercent > 0 && sl_dist > 0)
   {
      double tick_size  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
      double tick_value = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
      double loss_per_lot = (tick_size > 0) ? sl_dist / tick_size * tick_value : 0;
      if(loss_per_lot > 0)
         lots = AccountInfoDouble(ACCOUNT_EQUITY) * InpRiskPercent / 100.0 / loss_per_lot;
   }
   if(InpScaleByVolMult && vol_mult > 0.1)
      lots = lots / MathMax(0.5, MathMin(2.0, vol_mult));
   if(step <= 0) step = 0.01;
   lots = MathFloor(lots / step + 1e-9) * step;
   return MathMax(vmin, MathMin(vmax, lots));
}

void OnTick()
{
   datetime bar0 = iTime(_Symbol, PERIOD_M1, 0);
   if(bar0 == 0 || bar0 == g_last_bar) return;
   g_last_bar = bar0;

   bool has_pos = InpEnableBreakout ? ManagePosition() : false;
   datetime bar1 = iTime(_Symbol, PERIOD_M1, 1);
   int k = FindRow((long)bar1);
   if(k < 0)
   {
      if((long)bar1 >= g_time[0] && (long)bar1 <= g_time[g_n - 1]) g_missing++;
      return;
   }
   if(g_flag[k] == 0) return;

   vectorf out;
   if(!Predict(k, out)) return;
   g_pred_count++;

   double active_prob = out[0];
   double vol_mult    = out[1];
   double atr         = g_atr[k];
   string state       = (active_prob >= InpActiveThreshold) ? "ACTIVE" : "QUIET";

   if(InpEnableBreakout && !has_pos && active_prob >= InpActiveThreshold && atr > 0)
   {
      double c1 = iClose(_Symbol, PERIOD_M1, 1);
      int hh_idx = iHighest(_Symbol, PERIOD_M1, MODE_HIGH, InpBreakoutBars, 2);
      int ll_idx = iLowest(_Symbol, PERIOD_M1, MODE_LOW, InpBreakoutBars, 2);
      double hh = (hh_idx >= 0) ? iHigh(_Symbol, PERIOD_M1, hh_idx) : 0;
      double ll = (ll_idx >= 0) ? iLow(_Symbol, PERIOD_M1, ll_idx) : 0;
      int digits = (int)SymbolInfoInteger(_Symbol, SYMBOL_DIGITS);
      double tp_d = InpTP_ATR * atr, sl_d = InpSL_ATR * atr;
      double lots = CalcLots(sl_d, vol_mult);
      string cmt = StringFormat("V9V p=%.2f vm=%.2f", active_prob, vol_mult);
      if(hh > 0 && c1 > hh)
      {
         double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
         if(trade.Buy(lots, _Symbol, ask, NormalizeDouble(ask - sl_d, digits), NormalizeDouble(ask + tp_d, digits), cmt))
         { state = "ACTIVE_BUY"; g_signals++; }
      }
      else if(ll > 0 && c1 < ll)
      {
         double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
         if(trade.Sell(lots, _Symbol, bid, NormalizeDouble(bid + sl_d, digits), NormalizeDouble(bid - tp_d, digits), cmt))
         { state = "ACTIVE_SELL"; g_signals++; }
      }
   }

   if(g_sig != INVALID_HANDLE)
      FileWrite(g_sig, TimeToString(bar1, TIME_DATE | TIME_MINUTES),
                DoubleToString(active_prob, 6), DoubleToString(vol_mult, 6), DoubleToString(atr, 3), state);
}

void DumpTrades()
{
   if(!HistorySelect(0, TimeCurrent() + 86400)) return;
   int fh = FileOpen("tcn_v9_trades_2026.csv", FILE_WRITE | FILE_CSV | FILE_ANSI | FILE_COMMON, ',');
   if(fh == INVALID_HANDLE) return;
   FileWrite(fh, "position_id", "side", "open_time", "open_price", "sl", "tp", "volume", "signal",
             "close_time", "close_price", "reason", "profit", "swap", "commission", "net");
   int total = HistoryDealsTotal();
   for(int i = 0; i < total; i++)
   {
      ulong d = HistoryDealGetTicket(i);
      if((ulong)HistoryDealGetInteger(d, DEAL_MAGIC) != InpMagic) continue;
      if(HistoryDealGetInteger(d, DEAL_ENTRY) != DEAL_ENTRY_IN) continue;
      long pid = HistoryDealGetInteger(d, DEAL_POSITION_ID);
      datetime otime = (datetime)HistoryDealGetInteger(d, DEAL_TIME);
      string side = (HistoryDealGetInteger(d, DEAL_TYPE) == DEAL_TYPE_BUY) ? "BUY" : "SELL";
      double oprice = HistoryDealGetDouble(d, DEAL_PRICE), vol = HistoryDealGetDouble(d, DEAL_VOLUME);
      double sl = HistoryDealGetDouble(d, DEAL_SL), tp = HistoryDealGetDouble(d, DEAL_TP);
      string cmt = HistoryDealGetString(d, DEAL_COMMENT);
      double comm = HistoryDealGetDouble(d, DEAL_COMMISSION), profit = 0, swap = 0, cprice = 0;
      datetime ctime = 0;
      string reason = "open";
      for(int j = i + 1; j < total; j++)
      {
         ulong e = HistoryDealGetTicket(j);
         if(HistoryDealGetInteger(e, DEAL_POSITION_ID) != pid) continue;
         long ent = HistoryDealGetInteger(e, DEAL_ENTRY);
         if(ent != DEAL_ENTRY_OUT && ent != DEAL_ENTRY_OUT_BY) continue;
         profit += HistoryDealGetDouble(e, DEAL_PROFIT);
         swap   += HistoryDealGetDouble(e, DEAL_SWAP);
         comm   += HistoryDealGetDouble(e, DEAL_COMMISSION);
         cprice  = HistoryDealGetDouble(e, DEAL_PRICE);
         ctime   = (datetime)HistoryDealGetInteger(e, DEAL_TIME);
         reason  = EnumToString((ENUM_DEAL_REASON)HistoryDealGetInteger(e, DEAL_REASON));
      }
      FileWrite(fh, IntegerToString(pid), side, TimeToString(otime, TIME_DATE | TIME_SECONDS), DoubleToString(oprice, 3),
                DoubleToString(sl, 3), DoubleToString(tp, 3), DoubleToString(vol, 2), cmt,
                ctime > 0 ? TimeToString(ctime, TIME_DATE | TIME_SECONDS) : "", DoubleToString(cprice, 3), reason,
                DoubleToString(profit, 2), DoubleToString(swap, 2), DoubleToString(comm, 2), DoubleToString(profit + swap + comm, 2));
   }
   FileClose(fh);
}

void OnDeinit(const int reason)
{
   PrintFormat("V9_VOL 推理 %d 次，开仓 %d 次；缺失 K 线 %d 根", g_pred_count, g_signals, g_missing);
   if(InpLogTrades && InpEnableBreakout) DumpTrades();
   if(g_sig != INVALID_HANDLE) { FileClose(g_sig); g_sig = INVALID_HANDLE; }
   if(g_onnx != INVALID_HANDLE) { OnnxRelease(g_onnx); g_onnx = INVALID_HANDLE; }
}
//+------------------------------------------------------------------+
