{
  perSystem = {
    config,
    pkgs,
    ...
  }: {
    devShells.default = pkgs.mkShell {
      packages = [config.rust.nightly pkgs.cargo-nextest];
      shellHook = ''
        echo "holeinone dev shell, $(rustc --version); MSRV ${config.rust.msrvVersion}"
      '';
    };
  };
}
