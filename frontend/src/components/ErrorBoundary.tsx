import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle } from "lucide-react";

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    message: "",
  };

  public static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message };
  }

  public componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("VeriStat UI ErrorBoundary caught:", error, info);
  }

  public render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-5 text-rose-200">
          <div className="flex items-center gap-2 font-semibold">
            <AlertTriangle className="h-5 w-5 text-rose-400" />
            <span>{this.props.fallbackTitle ?? "Component failed to render"}</span>
          </div>
          <p className="mt-2 text-xs text-rose-300/80">{this.state.message}</p>
        </div>
      );
    }
    return this.props.children;
  }
}
