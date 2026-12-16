{
  perSystem = {
    config,
    pkgs,
    ...
  }: {
    devShells.default = pkgs.mkShell {
      packages = [config.rust.nightly pkgs.cargo-nextest pkgs.cargo-deny];
      shellHook = ''
        echo "holeinone dev shell, $(rustc --version); MSRV ${config.rust.msrvVersion}"
      '';
    };
  };
}
