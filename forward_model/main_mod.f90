module main
  
  implicit none

contains 
  subroutine forward(temp,logg,R2D2,gasname,molmass,logVMR,pcover, &
       cloudmap,cloudname,sizdist,clouddata,miewave,mierad,&
       cloudrad,cloudsig,cloudprof,&
       inlinetemps,inpress,inwavenum,linelist,cia,ciatemp,use_disort,&
       gnostics,do_bff,bff,&
       out_spec,cl_phot_press,oth_phot_press,cfunc,&
       diag_opd,diag_layer,diag_tlev,diag_time)
    
    use sizes
    use common_arrays
    use define_types
    use phys_const
    use atmos_ops
    use gas_opacity
    use clouds
    use setup_RT
    
    implicit none
    
    
    ! input variables
    double precision,INTENT(IN):: temp(:)
    real, INTENT(IN) :: R2D2, logg
    real,dimension(npatch) :: pcover
    integer,intent(INOUT) :: sizdist(:)
    integer,INTENT(INOUT):: cloudmap(:,:)
    character(len=15),intent(inout) :: gasname(:)
    real, intent(inout) :: molmass(:)
    double precision, intent(inout) :: logVMR(:,:)
    character(len=50),INTENT(INOUT) :: cloudname(:)
    double precision,INTENT(INOUT) :: clouddata(:,:,:,:)
    double precision,INTENT(INOUT) :: miewave(:), mierad(:)
    double precision,INTENT(INOUT) :: cloudrad(:,:)
    double precision,INTENT(INOUT) :: cloudsig(:,:)
    double precision,INTENT(INOUT) :: cloudprof(:,:)
    double precision,intent(inout) :: inwavenum(:)
    real,intent(inout) :: inlinetemps(:)
    real,intent(in) :: inpress(:)
    real,intent(inout):: linelist(:,:,:,:)
    double precision,intent(inout):: bff(:,:)
    real, dimension(nciatemps), intent(in):: ciatemp
    real, intent(inout) :: cia(:,:,:)
    double precision,INTENT(INOUT) :: out_spec(:,:)
    double precision,INTENT(INOUT) :: cl_phot_press(:,:), oth_phot_press(:,:)
    double precision,INTENT(INOUT) :: cfunc(:,:,:)
    ! Optional diagnostics for backend validation (see marv_diag in marv.f90).
    ! diag_opd(7,npatch,nlayers,nwave): opacities just before radiative transfer
    !   1 lines, 2 CIA, 3 Rayleigh, 4 H- bf/ff, 5 cloud extinction,
    !   6 cloud scattering, 7 cloud asymmetry parameter gg
    ! diag_layer(nlayers,10): temp, press, dz, dp, ndens, mu, fH2, fHe, fH, fHmin
    ! diag_tlev(nlayers+1): level temperatures passed to the RT solver
    double precision,INTENT(INOUT),optional :: diag_opd(:,:,:,:)
    double precision,INTENT(INOUT),optional :: diag_layer(:,:)
    double precision,INTENT(INOUT),optional :: diag_tlev(:)
    ! diag_time(5): wall-clock seconds for setup, line opacity, continuum
    !   (H- bff + Rayleigh + CIA), clouds (incl. patch copy), radiative transfer
    double precision,INTENT(INOUT),optional :: diag_time(:)
    integer(kind=8) :: clk(0:5), clk_rate, clk_rt0
    !double precision,intent(inout)::specflux(:)
    real:: metal,grav,test,tau1
    ! counters
    integer :: ch4index,ipatch,icloud,ilayer,iwave,igas,nw1,nw2,use_disort
    integer :: do_bff,gnostics
    real:: totcover, fboth, fratio, tstart,tfinish, opstart,opfinish,allelse
    double precision :: trace, remain, bulk, fscale
    logical :: bulk_from_table
    real:: linstart, linfinish,distart, difinish,cloudstart,cloudfinish
    real:: bfstart,bffinish
    
    ! HARD CODED to do line and CIA opacity calcs and everything
    ! apart from dust for first patch
    ! and copy to rest of patches before disort

    call system_clock(clk(0), clk_rate)
    call init_all
    !wavenum[nwave],wavelen[nwave])

    !write(1,*) 'here main 69'


    do ipatch = 1, npatch
       call init_column(patch(ipatch)%atm)
    end do
    
    patch(1)%atm%temp = temp
   
    wavenum = inwavenum
    linetemps = inlinetemps
    press = inpress

    call set_pressure_scale

    ! TEST LINE - set artificial temp profile
    !patch(1)%atm%temp = 300. + (((patch(1)%atm%press/1000.) / 0.1)**1.1)


    
    ch4index=0
    do igas = 1, ngas
       do ilayer = 1, nlayers
          
          patch(1)%atm(ilayer)%gas(igas)%name = trim(gasname(igas))
          patch(1)%atm(ilayer)%gas(igas)%VMR = 10.**(logVMR(igas,ilayer))
          patch(1)%atm(ilayer)%gas(igas)%molmass = molmass(igas)
       end do
       if ((trim(patch(1)%atm(1)%gas(igas)%name) .eq. "ch4") .or. (trim(patch(1)%atm(1)%gas(igas)%name) .eq. "12C1H4")) then
          ch4index = igas
       end if

    end do

    ! With do_bff = 1 and a 5-row bff (log10 fractions of e-, H, H-, H2, He
    ! from the chemical equilibrium table), the H2 and He fractions come from
    ! the table too, and all five are scaled to fill what the trace gases
    ! leave (below). With 3 rows (older set-ups), H2/He are split 0.84:0.16
    ! from 1 - (trace + e- + H + H-), as before.
    bulk_from_table = (do_bff .eq. 1) .and. (size(bff,1) .ge. 5)
    if (do_bff .eq. 1) then
       patch(1)%atm%fe = 10.**bff(1,:)
       patch(1)%atm%fH = 10.**bff(2,:)
       patch(1)%atm%fHmin = 10.**bff(3,:)
       if (bulk_from_table) then
          patch(1)%atm%fH2 = 10.**bff(4,:)
          patch(1)%atm%fHe = 10.**bff(5,:)
       end if
    else
       patch(1)%atm%fe = 0.
       patch(1)%atm%fH = 0.
       patch(1)%atm%fHmin = 0.
    endif
   
    grav = 10**(logg) / 100.
    
    
    ! now let's check how long this takes
    
    call cpu_time(tstart)
    
    
   !write(1,*) 'here main 121'   
    ! now H2 and He fractions and mu for each layer
    do ilayer = 1, nlayers

       if (bulk_from_table) then
          ! scale e-, H, H-, H2 and He together so that they fill what the
          ! trace gases leave: the fractions sum to 1 and mu stays positive.
          ! (If the trace gases alone reach 1 the five are set to zero; the
          ! caller flags such a model as invalid.)
          trace = 0d0
          do igas = 1, ngas
             trace = trace + patch(1)%atm(ilayer)%gas(igas)%VMR
          end do
          remain = 1d0 - trace
          bulk = patch(1)%atm(ilayer)%fe + patch(1)%atm(ilayer)%fH &
               + patch(1)%atm(ilayer)%fHmin + patch(1)%atm(ilayer)%fH2 &
               + patch(1)%atm(ilayer)%fHe
          if (remain .gt. 0d0 .and. bulk .gt. 0d0) then
             fscale = remain / bulk
          else
             fscale = 0d0
          end if
          patch(1)%atm(ilayer)%fe = fscale * patch(1)%atm(ilayer)%fe
          patch(1)%atm(ilayer)%fH = fscale * patch(1)%atm(ilayer)%fH
          patch(1)%atm(ilayer)%fHmin = fscale * patch(1)%atm(ilayer)%fHmin
          patch(1)%atm(ilayer)%fH2 = fscale * patch(1)%atm(ilayer)%fH2
          patch(1)%atm(ilayer)%fHe = fscale * patch(1)%atm(ilayer)%fHe
       else
          allelse = sum(patch(1)%atm(ilayer)%gas%VMR) + patch(1)%atm(ilayer)%fe &
               + patch(1)%atm(ilayer)%fH + patch(1)%atm(ilayer)%fHmin
          !write(*,*) allelse
          fboth = 1.0 - allelse

          ! hardcoded H/He ratio
          ! from solar abundance of 91.2 by number H, 8.7 by number He
          fratio = 0.84
          patch(1)%atm(ilayer)%fH2 = fratio * fboth
          patch(1)%atm(ilayer)%fHe = (1.0  - fratio) * fboth
       end if

       patch(1)%atm(ilayer)%mu = (patch(1)%atm(ilayer)%fH2 * XH2) + &
            (patch(1)%atm(ilayer)%fHe * XHe) + &
            (patch(1)%atm(ilayer)%fH * XH) + &
            (patch(1)%atm(ilayer)%fHmin * XH) + &
            sum(patch(1)%atm(ilayer)%gas%VMR * patch(1)%atm(ilayer)%gas%molmass)
       !write(*,*) patch(1)%atm(ilayer)%mu
    end do
    ! now we want the layer thickness in LENGTH units
    
!    write(*,*) "Test line main L164. mu at layer 6 is: ", patch(1)%atm(6)%mu
    call layer_thickness(grav)
    
    ! now get number density of layers
    ! number density in /m3:
    ! pressure is in bar... so x1e5 to get N/m2
    
    patch(1)%atm%ndens = 1.e+5 * patch(1)%atm%press  / (K_BOLTZ * patch(1)%atm%temp)
    
      ! zero all the opacities
    do ipatch = 1, npatch
       do ilayer = 1, nlayers
          patch(ipatch)%atm(ilayer)%opd_scat = 0d0
          patch(ipatch)%atm(ilayer)%gg = 0d0
          patch(ipatch)%atm(ilayer)%opd_CIA = 0d0
          patch(ipatch)%atm(ilayer)%opd_ext = 0d0
          patch(ipatch)%atm(ilayer)%opd_lines = 0d0
          patch(ipatch)%atm(ilayer)%opd_rayl = 0d0
          patch(ipatch)%atm(ilayer)%opd_hmbff = 0d0          
       end do
    end do
    
    wavelen = 1e4 / wavenum
    
     
    call cpu_time(opstart)
    call system_clock(clk(1))
    ! now mix the gases in each layer to get optical depth from lines
    do ilayer = 1, nlayers
       call line_mixer(patch(1)%atm(ilayer),patch(1)%atm(ilayer)%opd_lines,ilayer,linelist)
    end do
    call system_clock(clk(2))
    
    ! get the bff opacities
    if (do_bff .eq. 1) then
       call get_hmbff
    end if
    
    ! now the Rayleigh scattering
    call get_ray(ch4index)

    ! now let's get the CIA.  
    call get_cia(cia,ciatemp,grav,ch4index)

    
    call cpu_time(opfinish)
    call system_clock(clk(3))
    
    
     
    ! COPY ALL PATCH 1 PROPERTIES TO OTHER PATCHES BEFORE DOING CLOUDS
    
    if (npatch .gt. 1) then
       do ipatch = 1, npatch
          patch(ipatch)%atm = patch(1)%atm
       end do
    end if
    
    ! now put in the cloud details
    call cpu_time(cloudstart)
   !write(1,*) 'here main 202'   

    do ipatch = 1, npatch
     !write(1,*) 'here main 205'   
       
       
       patch(ipatch)%cover = pcover(ipatch)
      !write(1,*) 'here main 209'   
       !do icloud =1,nclouds
       !  !write(1,*) 'Cloud ',icloud,' patches ',cloudmap(:, icloud)
       !end do
       
       if (any(cloudmap(ipatch,:) .ne. 0)) then
          patch(ipatch)%cloudy = 1
          do icloud = 1, nclouds
           !write(1,*) 'here main 213'   

          
             ! in case of simple/generic/mixed cloud we won't be doing Mie coeffs
             ! we'll just use  rg, and rsig as w0 and gg
             ! for the cloud
             if (cloudmap(ipatch,icloud) .ne. 0) then

                do ilayer = 1, nlayers
                   !write(1,*) 'here main 242'
                   patch(ipatch)%atm(ilayer)%cloud(icloud)%name = cloudname(icloud)
                   patch(ipatch)%atm(ilayer)%cloud(icloud)%dtau1 = &
                        cloudprof(ilayer,icloud)
                   !write(1,*) 'dtau in layer ',ilayer,'= ', patch(ipatch)%atm(ilayer)%cloud(icloud)%dtau1
                   patch(ipatch)%atm(ilayer)%cloud(icloud)%rg = cloudrad(ilayer,icloud)
                   !write(1,*) 'rg in layer ',ilayer,'= ', patch(ipatch)%atm(ilayer)%cloud(icloud)%rg
                   
                   patch(ipatch)%atm(ilayer)%cloud(icloud)%rsig = cloudsig(ilayer,icloud)
                   !write(1,*) 'rsig in layer ',ilayer,'= ', patch(ipatch)%atm(ilayer)%cloud(icloud)%rsig
                end do ! layer loop
             end if ! cloudmap icloud if 
          end do ! cloud do
          call cloudcalcs(patch(ipatch)%atm,sizdist,miewave,mierad,clouddata)
              
         !write(1,*) 'here main 249'
          
         
          !do ilayer = 1,nlayers
          !   tau1 = tau1  + patch(1)%atm(ilayer)%cloud(1)%dtau1
          !end do
          !write(*,*)'cloud 1 total optical depth = ', tau1  
       else
          do ilayer = 1, nlayers
             patch(ipatch)%atm(ilayer)%gg = 0.0
             patch(ipatch)%atm(ilayer)%opd_scat = 0.0
             patch(ipatch)%atm(ilayer)%opd_ext = 0.0
          end do
       end if
       
    end do ! patch loop
    call cpu_time(cloudfinish)
    call system_clock(clk(4))
    totcover = sum(patch%cover)
    if (abs(1.0 - totcover) .gt. 0.001) then
       write(*,*) "Patch coverage doesn't sum to unity. Stopping."
       stop
    end if

    ! tests to see what's going to DISORT
    !do ipatch = 1, npatch
    !   do ilayer = 1, nlayers
    !      patch(ipatch)%atm(ilayer)%opd_lines = 0.
    !      patch(ipatch)%atm(ilayer)%opd_CIA = 0.
    !       end do
    !    end do

    ! A dummy (1,1,1,1) diag_opd skips the (large) opacity copy, e.g. when
    ! only stage timings are wanted.
    if (present(diag_opd)) then
     if (size(diag_opd,4) == nwave) then
       do ipatch = 1, npatch
          do ilayer = 1, nlayers
             diag_opd(1,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_lines
             diag_opd(2,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_CIA
             diag_opd(3,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_rayl
             diag_opd(4,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_hmbff
             diag_opd(5,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_ext
             diag_opd(6,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%opd_scat
             diag_opd(7,ipatch,ilayer,:) = patch(ipatch)%atm(ilayer)%gg
          end do
       end do
     end if
    end if
    if (present(diag_layer)) then
       diag_layer(:,1) = patch(1)%atm%temp
       diag_layer(:,2) = patch(1)%atm%press
       diag_layer(:,3) = patch(1)%atm%dz
       diag_layer(:,4) = patch(1)%atm%dp
       diag_layer(:,5) = patch(1)%atm%ndens
       diag_layer(:,6) = patch(1)%atm%mu
       diag_layer(:,7) = patch(1)%atm%fH2
       diag_layer(:,8) = patch(1)%atm%fHe
       diag_layer(:,9) = patch(1)%atm%fH
       diag_layer(:,10) = patch(1)%atm%fHmin
    end if
    if (present(diag_tlev)) then
       call set_temp_levels(diag_tlev)
    end if

    ! test line
    call cpu_time(distart)
    call system_clock(clk_rt0)

    
    call run_RT(out_spec(2,:),cl_phot_press,oth_phot_press,cfunc,use_disort,gnostics)
    call system_clock(clk(5))
    if (present(diag_time)) then
       ! diagnostics copy-out between clouds and RT is excluded from RT time
       diag_time(1:4) = dble(clk(1:4) - clk(0:3)) / dble(clk_rate)
       diag_time(5) = dble(clk(5) - clk_rt0) / dble(clk_rate)
    end if

    !allocate(out_spec(2,nwave))
    out_spec(1,:) = wavelen
    out_spec(2,:) = out_spec(2,:) * R2D2
    ! scale by r2d2
    
    call cpu_time(difinish)
    
    
    call cpu_time(tfinish)
    
   !write(1,*) "Time elapsed :", (tfinish - tstart), " seconds"
    
   !write(1,*) "Opacity interpolations took : ", (opfinish - opstart), " seconds"

   !write(1,*) "Cloud bits took: ", (cloudfinish - cloudstart), " seconds"
   !write(1,*) "RT took : ", (difinish - distart), " seconds"

    deallocate(wavelen,wavenum)
    do ipatch = 1, npatch
       do ilayer= 1, nlayers
          deallocate(patch(ipatch)%atm(ilayer)%opd_ext,&
               patch(ipatch)%atm(ilayer)%opd_scat,&
               patch(ipatch)%atm(ilayer)%opd_lines, &
               patch(ipatch)%atm(ilayer)%opd_cia, &
               patch(ipatch)%atm(ilayer)%opd_hmbff,&
               patch(ipatch)%atm(ilayer)%gg,&
               patch(ipatch)%atm(ilayer)%cloud,&
               patch(ipatch)%atm(ilayer)%gas)
       end do
       deallocate(patch(ipatch)%atm)
    end do
   
  end subroutine forward

  
end module main
