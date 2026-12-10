import { useEffect, useState } from "react";
import { Activity, Loader2, WifiOff } from "lucide-react";
import { checkHealth } from "../api/client";

interface ColdStartBannerProps {
  onStatusChange?: (ready: boolean) => void;
}

export function ColdStartBanner({ onStatusChange }: ColdStartBannerProps) {
  const [status, setStatus] = useState<"checking" | "ready" | "offline">("checking");
  const [version, setVersion] = useState<string>("");

  useEffect(() => {
    let active = true;
    const ping = async () => {
      try {
        const res = await checkHealth();
        if (!active) return;
        setVersion(res.engine_version);
        setStatus("ready");
        onStatusChange?.(true);
      } catch {
        if (!active) return;
        setStatus("offline");
        onStatusChange?.(false);
      }
    };
    void ping();
    return () => {
      active = false;
    };
  }, [onStatusChange]);

  if (status === "ready") {
    return (
      <div className="flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-950/30 px-3 py-1 text-xs font-medium text-emerald-300">
        <Activity className="h-3.5 w-3.5 text-emerald-400" />
        <span>Engine v{version} Online</span>
      </div>
    );
  }

  if (status === "checking") {
    return (
      <div className="flex items-center gap-2 rounded-full border border-amber-500/30 bg-amber-950/30 px-3 py-1 text-xs font-medium text-amber-200">
        <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
        <span>Waking up VeriStat Engine...</span>
      </div>
    );
  }

  return (
    <div className="flex items-center gap-2 rounded-full border border-rose-500/30 bg-rose-950/30 px-3 py-1 text-xs font-medium text-rose-200">
      <WifiOff className="h-3.5 w-3.5 text-rose-400" />
      <span>API Unreachable (check backend server)</span>
    </div>
  );
}
